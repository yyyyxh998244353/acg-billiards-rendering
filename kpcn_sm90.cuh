#ifndef ACG_KPCN_SM90_CUH_INCLUDED
#define ACG_KPCN_SM90_CUH_INCLUDED

// Pure-CUDA Hopper sm_90 FP16 Tensor Core (mma.sync.aligned.m16n8k16) Tiny Temporal
// Kernel-Predicting CNN (KPCN) post-SVGF demodulated residual denoiser.
//
// Design invariants:
//   1. Strictly energy-conserving & zero micro-weave hallucination:
//      - Operates strictly on demodulated diffuse/indirect irradiance.
//      - Strictly bypasses glass, background/miss, and balls (is_glass != 0 || mid < 0 || mid >= 100).
//      - Predicts per-pixel separable 5-tap Horizontal + 5-tap Vertical softmax filter weights
//        (non-negative, summing to 1.0 each) plus sigmoid temporal blend alpha in [0.05, 1.0].
//      - Respects mesh_id boundaries during both 5-tap H and 5-tap V apply with renormalization.
//      - Micro-weave albedo remodulation, direct_hist, and planar caustics (additive_rgb) are
//        applied untouched AFTER kernel prediction.
//   2. Hopper sm_90 Tensor-Core-native 16 -> 32 -> 32 -> 16 depthwise-separable CNN:
//      - Input (16 ch, FP16): [irrad_rgb, var_luma, prev_rgb, hist_len_norm,
//                              direct_rgb, nx, ny, nz, depth_norm, wake_flag]
//      - Layer 1: 3x3 depthwise (16) in SMEM + 1x1 pointwise (16 -> 32) mma.m16n8k16 + ReLU
//      - Layer 2: 3x3 depthwise (32) in SMEM + 1x1 pointwise (32 -> 32) mma.m16n8k16 + residual + ReLU
//      - Layer 3: register-chained 1x1 pointwise (32 -> 16) mma.m16n8k16 -> softmax(0..4), softmax(5..9), sigmoid(10)
//      - Static SMEM: 26,624 bytes (26.0 KB <= 32 KB), XOR-swizzled for 0 bank conflicts.
//      - Launch bounds: (128, 4), target <= 96r, 0/0 spill, < 0.8 ms @ 1280x720 on H100.
//   3. Zero external dependencies: includes CPU FP32 reference evaluator (kpcn_eval_cpu_ref),
//      exact host 32-lane mma.m16n8k16 tile emulator (kpcn_eval_tile_mma_emu), binary weight I/O
//      (magic "KPCN1\0\0\0"), and analytic variance-aware default weights.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <math.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "launch_map.h"
#include "svgf.h"
#include "svgf_cuda.cuh"
#include "kpcn2_trained_weights.h"

#ifdef __CUDACC__
#  include <cuda_fp16.h>
#  include <cuda_runtime.h>
#endif

namespace acg_kpcn {

// ---- Network & binary format constants ----

inline constexpr int kInChannels   = 16;
inline constexpr int kHidChannels  = 32;
inline constexpr int kOutChannels  = 16;
inline constexpr int kKernelTaps   = 5;
inline constexpr int kKernelRadius = 2;

inline constexpr int kDw1Count = kInChannels * 9;              // 144
inline constexpr int kPw1Count = kHidChannels * kInChannels;   // 512
inline constexpr int kDw2Count = kHidChannels * 9;             // 288
inline constexpr int kPw2Count = kHidChannels * kHidChannels;  // 1024
inline constexpr int kPw3Count = kOutChannels * kHidChannels;  // 512

inline constexpr float kAlphaMin  = 0.05f;
inline constexpr float kAlphaSpan = 0.95f;

// CTA tiling geometry (16x8 output pixels per 128-thread / 4-warp CTA):
inline constexpr int kTileW = 16;
inline constexpr int kTileH = 8;
inline constexpr int kOutPx = kTileW * kTileH;          // 128 (8 m16 tiles)
inline constexpr int kL1W   = kTileW + 2;               // 18
inline constexpr int kL1H   = kTileH + 2;               // 10
inline constexpr int kL1Px  = kL1W * kL1H;              // 180
inline constexpr int kL1Pad = 192;                      // 12 m16 tiles
inline constexpr int kInW   = kTileW + 4;               // 20
inline constexpr int kInH   = kTileH + 4;               // 12
inline constexpr int kInPx  = kInW * kInH;              // 240

inline constexpr std::uint32_t kFormatVersion = 1u;
inline constexpr std::uint32_t kDtypeFp32     = 0u;
inline constexpr std::uint32_t kDtypeFp16     = 1u;

// ---- KPCN2 (Pre-SVGF 3-scale non-separable neural-bilateral) constants ----

inline constexpr int kV2OutChannels   = 32;
inline constexpr int kV2KernelSpatial = 3;
inline constexpr int kV2NumScales     = 3; // step = 1, 2, 4
inline constexpr int kV2Pw3Count      = kV2OutChannels * kHidChannels; // 1024
inline constexpr std::uint32_t kV2FormatVersion = 2u;

// Fixed int8 logit quantization scale (1/16, range [-8.0, +7.9375]) and edge-stop scales:
//   - beta_{l,s}: softplus(q) -> SVGF epoch-0 = 0.25 (q ~= -1.25)
//   - beta_n:     32.0 * softplus(q) -> SVGF epoch-0 = 128.0 (q ~= +4.0, range [0.01, 254.0])
//   - beta_z:      2.0 * softplus(q) -> SVGF epoch-0 = 1.0   (q ~= -0.4375, range [0.0007, 15.9])
inline constexpr float kV2LogitScale    = 1.0f / 16.0f;
inline constexpr float kV2LogitInvScale = 16.0f;
inline constexpr float kV2BetaNScale    = 32.0f;
inline constexpr float kV2BetaZScale    = 2.0f;

// Wave-21/22 opt-in KPCN2 apply guard bitmask (default guard_flags = 0u => bit-exact Wave-20):
//   - Bit 0 (kKpcn2GuardGeom):       4-neighbor stationary-ball rim bypass on Felt & hard ndot >= 0.80f cutoff.
//   - Bit 1 (kKpcn2GuardCrossScene): beta_l >= 0.22f floor + Step>=2 anti-doughnut cap (q_k <= q_center + 0.5f)
//                                    on non-direct-split surfaces or S1 Canonical (is_s1_canon != 0).
//   - Bit 2 (kKpcn2WriteFinalVar):   propagate post-KPCN2 variance into p.dst_var even when FuseRemod == true.
//   - Bit 3 (kKpcn2GuardSymSig):     symmetric luminance edge-stop sqrt(max(cvar, nvar)) (only for retrained weights).
//   - Bit 4 (kKpcn2GuardRimBidir):   8-neighbor ball-rim bypass on Felt & bidirectional 4-cardinal neighbor exclusion.
//   - Bit 5 (kKpcn2GuardChroma):     chroma-aware bilateral edge-stop: 0.5*|nlum-clum| + 0.5*max_c|nc-cc|.
inline constexpr std::uint8_t kKpcn2GuardGeom       = 1u << 0;
inline constexpr std::uint8_t kKpcn2GuardCrossScene = 1u << 1;
inline constexpr std::uint8_t kKpcn2WriteFinalVar   = 1u << 2;
inline constexpr std::uint8_t kKpcn2GuardSymSig     = 1u << 3;
inline constexpr std::uint8_t kKpcn2GuardRimBidir   = 1u << 4;
inline constexpr std::uint8_t kKpcn2GuardChroma     = 1u << 5;

// ---- Pure ACG_HD scalar, signed IEEE-754 FP16, and SMEM swizzle helpers ----

ACG_HD inline float kpcn_min(float a, float b) noexcept { return a < b ? a : b; }
ACG_HD inline float kpcn_max(float a, float b) noexcept { return a > b ? a : b; }
ACG_HD inline float kpcn_clamp(float x, float lo, float hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}
ACG_HD inline int kpcn_clamp_i(int x, int lo, int hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}
ACG_HD inline bool kpcn_isfinite(float v) noexcept {
    return acg_svgf_cuda::gpu_isfinite(v);
}

// Monotonic HDR feature compressor: maps [0, 1000] -> [0, 6.908], NaN/neg -> 0.
ACG_HD inline float kpcn_log1p_safe(float v) noexcept {
    if (!kpcn_isfinite(v) || v <= 0.f) return 0.f;
    const float c = (v < 1000.f) ? v : 1000.f;
    return log1pf(c);
}

// Numerically stable softplus(x) = log(1 + exp(x)) and inverse softplus_inv(y) = log(exp(y) - 1).
ACG_HD inline float kpcn_softplus(float x) noexcept {
    if (!kpcn_isfinite(x)) return 0.f;
    if (x > 20.f) return x;
    if (x < -20.f) return expf(x);
    return log1pf(expf(x));
}

inline float kpcn_softplus_inv(float y) noexcept {
    const float yc = kpcn_max(y, 1.0e-6f);
    if (yc > 20.f) return yc;
    return logf(expm1f(yc));
}

// Quantize float logit to int8 with fixed scale 1/16 (range [-8.0, +7.9375], round-to-nearest-even).
ACG_HD ACG_ALWAYS_INLINE std::int8_t quantize_kpcn2_logit(float v) noexcept {
    if (!kpcn_isfinite(v)) return static_cast<std::int8_t>(0);
    const float scaled = kpcn_clamp(v * kV2LogitInvScale, -128.0f, 127.0f);
    return static_cast<std::int8_t>(rintf(scaled));
}

ACG_HD ACG_ALWAYS_INLINE float dequantize_kpcn2_logit(std::int8_t q) noexcept {
    return static_cast<float>(q) * kV2LogitScale;
}

// Signed IEEE-754 binary16 round-to-nearest-even (clamping finite values to [-65504, 65504],
// NaN -> +0.0). Matches CUDA __float2half_rn bit-for-bit on host and device.
ACG_HD inline std::uint16_t float_to_fp16_rn(float v) noexcept {
    if (!kpcn_isfinite(v)) return 0u;
    const float c = kpcn_clamp(v, -65504.f, 65504.f);
#ifdef __CUDA_ARCH__
    return static_cast<std::uint16_t>(__half_as_ushort(__float2half_rn(c)));
#else
    const std::uint32_t bits = acg_svgf_cuda::gpu_float_to_bits(c);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits == 0u) return static_cast<std::uint16_t>(sign);
    const std::uint32_t exp32 = (abs_bits >> 23) & 0xffu;
    const std::uint32_t mant = abs_bits & 0x7fffffu;
    if (exp32 >= 113u) {
        std::uint32_t h_exp = exp32 - 112u;
        const std::uint32_t round_add = 0x0fffu + ((mant >> 13) & 1u);
        std::uint32_t h_mant = (mant + round_add) >> 13;
        if (h_mant == 0x400u) {
            h_mant = 0u;
            ++h_exp;
        }
        if (h_exp >= 31u) {
            return static_cast<std::uint16_t>(sign | 0x7bffu);
        }
        return static_cast<std::uint16_t>(sign | (h_exp << 10) | h_mant);
    }
    const std::uint32_t rshift = (113u - exp32) + 13u;
    if (rshift > 24u) return static_cast<std::uint16_t>(sign);
    const std::uint32_t sig = 0x800000u | mant;
    std::uint32_t q = sig >> rshift;
    const std::uint32_t half_ulp = 1u << (rshift - 1u);
    const std::uint32_t rem = sig & ((1u << rshift) - 1u);
    if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
    return static_cast<std::uint16_t>(sign | q);
#endif
}

ACG_HD inline float fp16_to_float(std::uint16_t h) noexcept {
    return acg_svgf_cuda::gpu_fp16_to_float(h);
}

ACG_HD inline std::uint32_t pack_f32x2_to_h2_bits(float lo, float hi) noexcept {
#ifdef __CUDA_ARCH__
    const float clo = kpcn_isfinite(lo) ? kpcn_clamp(lo, -65504.f, 65504.f) : 0.f;
    const float chi = kpcn_isfinite(hi) ? kpcn_clamp(hi, -65504.f, 65504.f) : 0.f;
    const __half2 h2 = __float22half2_rn(make_float2(clo, chi));
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &h2, sizeof(bits));
    return bits;
#else
    return static_cast<std::uint32_t>(float_to_fp16_rn(lo)) |
           (static_cast<std::uint32_t>(float_to_fp16_rn(hi)) << 16);
#endif
}

ACG_HD inline void unpack_h2_to_f32x2(std::uint32_t bits, float& lo, float& hi) noexcept {
#ifdef __CUDA_ARCH__
    __half2 h2;
    std::memcpy(&h2, &bits, sizeof(bits));
    const float2 f2 = __half22float2(h2);
    lo = f2.x;
    hi = f2.y;
#else
    lo = fp16_to_float(static_cast<std::uint16_t>(bits & 0xffffu));
    hi = fp16_to_float(static_cast<std::uint16_t>(bits >> 16));
#endif
}

// Conflict-free XOR SMEM column swizzles for 16-FP16 (8 u32) and 32-FP16 (16 u32) rows.
// Maps all 32 warp lanes in mma.m16n8k16 loads/stores onto 32 distinct SMEM banks with 0B padding.
ACG_HD constexpr int swiz16(int row, int col_h2) noexcept {
    return col_h2 ^ (row & 4);
}

ACG_HD constexpr int swiz32(int row, int col_h2) noexcept {
    return col_h2 ^ ((row & 6) << 1);
}

inline std::uint32_t fnv1a_32(const void* data, std::size_t nbytes) noexcept {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    std::uint32_t h = 0x811c9dc5u;
    for (std::size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<std::uint32_t>(bytes[i]);
        h *= 0x01000193u;
    }
    return h;
}

// ---- Weight binary header, device weights, host weights & analytic initializers ----

struct KpcnBinaryHeader {
    char magic[8];          // {'K','P','C','N','1','\0','\0','\0'}
    std::uint32_t version;  // 1
    std::uint32_t dtype;    // 0 = FP32 weights, 1 = FP16 weights (biases always FP32)
    std::uint32_t c_in;     // 16
    std::uint32_t c_hid;    // 32
    std::uint32_t c_out;    // 16
    std::uint32_t k_spatial;// 5
    std::uint32_t flags;    // reserved 0
    std::uint32_t checksum; // FNV-1a 32-bit of payload bytes (0 = unchecked)
};
static_assert(sizeof(KpcnBinaryHeader) == 40 && std::is_trivially_copyable_v<KpcnBinaryHeader>,
              "KpcnBinaryHeader must be 40-byte trivially copyable");

// 16-byte aligned, trivially copyable device weight pack (6,144 bytes -> 100% L1/L2 resident).
// Pointwise matrices are stored row-major [C_out, C_in] packed as half2 (uint32_t), which is
// natively column-major B[K, N] for mma.sync.aligned.m16n8k16.row.col with zero transpose!
struct alignas(16) KpcnDeviceWeights {
    float dw1_w[kDw1Count];                         // 576 B:  [16][9]
    float dw2_w[kDw2Count];                         // 1152 B: [32][9]
    std::uint32_t pw1_w_h2[kHidChannels * 8];       // 1024 B: [32][16] FP16 -> [32][8] half2
    std::uint32_t pw2_w_h2[kHidChannels * 16];      // 2048 B: [32][32] FP16 -> [32][16] half2
    std::uint32_t pw3_w_h2[kOutChannels * 16];      // 1024 B: [16][32] FP16 -> [16][16] half2
    float pw1_b[kHidChannels];                      // 128 B
    float pw2_b[kHidChannels];                      // 128 B
    float pw3_b[kOutChannels];                      // 64 B
};
static_assert(sizeof(KpcnDeviceWeights) == 6144 &&
              std::is_trivially_copyable_v<KpcnDeviceWeights>,
              "KpcnDeviceWeights must be 6144 bytes and trivially copyable");

struct KpcnWeights {
    float dw1_w[kDw1Count]{};
    float pw1_w[kPw1Count]{};
    float pw1_b[kHidChannels]{};
    float dw2_w[kDw2Count]{};
    float pw2_w[kPw2Count]{};
    float pw2_b[kHidChannels]{};
    float pw3_w[kPw3Count]{};
    float pw3_b[kOutChannels]{};

    KpcnDeviceWeights to_device_weights() const noexcept {
        KpcnDeviceWeights d{};
        for (int i = 0; i < kDw1Count; ++i) d.dw1_w[i] = dw1_w[i];
        for (int i = 0; i < kDw2Count; ++i) d.dw2_w[i] = dw2_w[i];
        for (int r = 0; r < kHidChannels; ++r) {
            for (int c = 0; c < kInChannels / 2; ++c) {
                d.pw1_w_h2[r * 8 + c] = pack_f32x2_to_h2_bits(
                    pw1_w[r * kInChannels + 2 * c], pw1_w[r * kInChannels + 2 * c + 1]);
            }
            d.pw1_b[r] = pw1_b[r];
        }
        for (int r = 0; r < kHidChannels; ++r) {
            for (int c = 0; c < kHidChannels / 2; ++c) {
                d.pw2_w_h2[r * 16 + c] = pack_f32x2_to_h2_bits(
                    pw2_w[r * kHidChannels + 2 * c], pw2_w[r * kHidChannels + 2 * c + 1]);
            }
            d.pw2_b[r] = pw2_b[r];
        }
        for (int r = 0; r < kOutChannels; ++r) {
            for (int c = 0; c < kHidChannels / 2; ++c) {
                d.pw3_w_h2[r * 16 + c] = pack_f32x2_to_h2_bits(
                    pw3_w[r * kHidChannels + 2 * c], pw3_w[r * kHidChannels + 2 * c + 1]);
            }
            d.pw3_b[r] = pw3_b[r];
        }
        return d;
    }
};

// Analytic identity weights: w_h ~= [0, 0, 1, 0, 0], w_v ~= [0, 0, 1, 0, 0], alpha ~= 1.0.
inline void init_identity_weights(KpcnWeights& w) noexcept {
    w = KpcnWeights{};
    for (int c = 0; c < kInChannels; ++c) w.dw1_w[c * 9 + 4] = 1.0f;
    for (int c = 0; c < kHidChannels; ++c) w.dw2_w[c * 9 + 4] = 0.0f;
    const float id_logits[5] = {-12.0f, -12.0f, 0.0f, -12.0f, -12.0f};
    for (int k = 0; k < 5; ++k) {
        w.pw3_b[k]     = id_logits[k];
        w.pw3_b[5 + k] = id_logits[k];
    }
    w.pw3_b[10] = 12.0f; // alpha ~= 0.999994
}

// Analytic variance- & wake-aware gentle Gaussian default weights so ACG_KPCN=1 works
// safely out-of-the-box before loading trained .bin weights:
//   - Converged low-variance static pixels: sharp near-identity (~0.90 center weight)
//   - High-variance noisy pixels (ch 3 = log1p(var_luma)): smooth 5-tap Gaussian widening
//   - Shadow wake / disocclusion (ch 15 = wake_flag): alpha -> 0.996 (zero shadow ghosting)
//   - Converged history (ch 7 = hist_len_norm): gentle temporal stabilization (alpha ~ 0.68..0.83)
inline void init_default_weights(KpcnWeights& w) noexcept {
    w = KpcnWeights{};
    // Layer 1 DW1: center delta for all 16 channels; mild 3x3 average on variance channel 3.
    for (int c = 0; c < kInChannels; ++c) w.dw1_w[c * 9 + 4] = 1.0f;
    const float v_k[9] = {0.0625f, 0.125f, 0.0625f,
                          0.125f,  0.25f,  0.125f,
                          0.0625f, 0.125f, 0.0625f};
    for (int k = 0; k < 9; ++k) w.dw1_w[3 * 9 + k] = v_k[k];

    // Layer 1 PW1: route nonnegative signals through ReLU into H1[0..2].
    w.pw1_w[0 * kInChannels + 3]  = 1.0f; // H1[0] = smoothed log1p(var_luma)
    w.pw1_w[1 * kInChannels + 15] = 1.0f; // H1[1] = wake_flag
    w.pw1_w[2 * kInChannels + 7]  = 1.0f; // H1[2] = hist_len_norm

    // Layer 2: zero conv weights -> residual skip passes H2 = ReLU(H1) = H1 cleanly.

    // Layer 3: base sharp Gaussian + variance-adaptive widening + wake-responsive alpha.
    const float base_logits[5] = {-5.0f, -3.0f, 0.0f, -3.0f, -5.0f};
    for (int k = 0; k < 5; ++k) {
        w.pw3_b[k]     = base_logits[k];
        w.pw3_b[5 + k] = base_logits[k];
    }
    w.pw3_w[0 * kHidChannels + 0] = 1.2f; // dx = -2 widens with var_luma
    w.pw3_w[1 * kHidChannels + 0] = 1.8f; // dx = -1 widens with var_luma
    w.pw3_w[3 * kHidChannels + 0] = 1.8f; // dx = +1 widens with var_luma
    w.pw3_w[4 * kHidChannels + 0] = 1.2f; // dx = +2 widens with var_luma
    w.pw3_w[5 * kHidChannels + 0] = 1.2f; // dy = -2 widens with var_luma
    w.pw3_w[6 * kHidChannels + 0] = 1.8f; // dy = -1 widens with var_luma
    w.pw3_w[8 * kHidChannels + 0] = 1.8f; // dy = +1 widens with var_luma
    w.pw3_w[9 * kHidChannels + 0] = 1.2f; // dy = +2 widens with var_luma

    w.pw3_b[10]                    =  1.5f; // base alpha ~= 0.827
    w.pw3_w[10 * kHidChannels + 1] =  4.0f; // wake_flag=1 -> alpha ~= 0.996
    w.pw3_w[10 * kHidChannels + 2] = -0.8f; // converged static -> alpha ~= 0.685
}

inline bool save_weights_file(const char* path, const KpcnWeights& w,
                              bool as_fp16 = true, std::string* err = nullptr) {
    if (!path || !*path) {
        if (err) *err = "KPCN weight path is empty";
        return false;
    }
    const std::size_t weight_elems = static_cast<std::size_t>(
        kDw1Count + kPw1Count + kDw2Count + kPw2Count + kPw3Count);
    const std::size_t bias_elems = static_cast<std::size_t>(
        kHidChannels + kHidChannels + kOutChannels);
    const std::size_t payload_bytes =
        weight_elems * (as_fp16 ? sizeof(std::uint16_t) : sizeof(float)) +
        bias_elems * sizeof(float);

    std::vector<std::uint8_t> payload;
    payload.reserve(payload_bytes);

    auto append_weights = [&](const float* src, int count) {
        if (as_fp16) {
            for (int i = 0; i < count; ++i) {
                const std::uint16_t h = float_to_fp16_rn(src[i]);
                payload.push_back(static_cast<std::uint8_t>(h & 0xffu));
                payload.push_back(static_cast<std::uint8_t>(h >> 8));
            }
        } else {
            const auto* p = reinterpret_cast<const std::uint8_t*>(src);
            payload.insert(payload.end(), p, p + static_cast<std::size_t>(count) * sizeof(float));
        }
    };
    auto append_f32 = [&](const float* src, int count) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(src);
        payload.insert(payload.end(), p, p + static_cast<std::size_t>(count) * sizeof(float));
    };

    append_weights(w.dw1_w, kDw1Count);
    append_weights(w.pw1_w, kPw1Count);
    append_f32(w.pw1_b, kHidChannels);
    append_weights(w.dw2_w, kDw2Count);
    append_weights(w.pw2_w, kPw2Count);
    append_f32(w.pw2_b, kHidChannels);
    append_weights(w.pw3_w, kPw3Count);
    append_f32(w.pw3_b, kOutChannels);

    KpcnBinaryHeader hdr{};
    const char magic[8] = {'K', 'P', 'C', 'N', '1', '\0', '\0', '\0'};
    std::memcpy(hdr.magic, magic, 8);
    hdr.version   = kFormatVersion;
    hdr.dtype     = as_fp16 ? kDtypeFp16 : kDtypeFp32;
    hdr.c_in      = static_cast<std::uint32_t>(kInChannels);
    hdr.c_hid     = static_cast<std::uint32_t>(kHidChannels);
    hdr.c_out     = static_cast<std::uint32_t>(kOutChannels);
    hdr.k_spatial = static_cast<std::uint32_t>(kKernelTaps);
    hdr.flags     = 0u;
    hdr.checksum  = fnv1a_32(payload.data(), payload.size());

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = std::string("failed to open KPCN weights for writing: ") + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
    if (!ofs.good()) {
        if (err) *err = std::string("failed writing KPCN weights: ") + path;
        return false;
    }
    return true;
}

inline bool load_weights_file(const char* path, KpcnWeights& out, std::string* err = nullptr) {
    if (!path || !*path) {
        if (err) *err = "KPCN weight path is empty";
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = std::string("failed to open KPCN weights: ") + path;
        return false;
    }
    KpcnBinaryHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs.good()) {
        if (err) *err = std::string("truncated KPCN header: ") + path;
        return false;
    }
    const char expected_magic[8] = {'K', 'P', 'C', 'N', '1', '\0', '\0', '\0'};
    if (std::memcmp(hdr.magic, expected_magic, 8) != 0) {
        if (err) *err = std::string("invalid KPCN magic (expected KPCN1): ") + path;
        return false;
    }
    if (hdr.version != kFormatVersion) {
        if (err) *err = "unsupported KPCN weights version: " + std::to_string(hdr.version);
        return false;
    }
    if (hdr.dtype != kDtypeFp32 && hdr.dtype != kDtypeFp16) {
        if (err) *err = "unsupported KPCN weights dtype: " + std::to_string(hdr.dtype);
        return false;
    }
    if (hdr.c_in != static_cast<std::uint32_t>(kInChannels) ||
        hdr.c_hid != static_cast<std::uint32_t>(kHidChannels) ||
        hdr.c_out != static_cast<std::uint32_t>(kOutChannels) ||
        hdr.k_spatial != static_cast<std::uint32_t>(kKernelTaps)) {
        if (err) *err = "KPCN weights shape mismatch (expected 16->32->32->16, k=5)";
        return false;
    }

    const bool is_fp16 = (hdr.dtype == kDtypeFp16);
    const std::size_t weight_elems = static_cast<std::size_t>(
        kDw1Count + kPw1Count + kDw2Count + kPw2Count + kPw3Count);
    const std::size_t bias_elems = static_cast<std::size_t>(
        kHidChannels + kHidChannels + kOutChannels);
    const std::size_t payload_bytes =
        weight_elems * (is_fp16 ? sizeof(std::uint16_t) : sizeof(float)) +
        bias_elems * sizeof(float);

    std::vector<std::uint8_t> payload(payload_bytes);
    ifs.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload_bytes));
    if (!ifs.good()) {
        if (err) *err = std::string("truncated KPCN weights payload: ") + path;
        return false;
    }
    if (hdr.checksum != 0u) {
        const std::uint32_t actual = fnv1a_32(payload.data(), payload.size());
        if (actual != hdr.checksum) {
            if (err) *err = std::string("KPCN weights checksum mismatch: ") + path;
            return false;
        }
    }

    KpcnWeights loaded{};
    std::size_t off = 0;
    auto read_weights = [&](float* dst, int count) {
        if (is_fp16) {
            for (int i = 0; i < count; ++i) {
                const std::uint16_t h = static_cast<std::uint16_t>(
                    static_cast<std::uint16_t>(payload[off]) |
                    (static_cast<std::uint16_t>(payload[off + 1]) << 8));
                dst[i] = fp16_to_float(h);
                off += 2;
            }
        } else {
            const std::size_t nb = static_cast<std::size_t>(count) * sizeof(float);
            std::memcpy(dst, payload.data() + off, nb);
            off += nb;
        }
    };
    auto read_f32 = [&](float* dst, int count) {
        const std::size_t nb = static_cast<std::size_t>(count) * sizeof(float);
        std::memcpy(dst, payload.data() + off, nb);
        off += nb;
    };

    read_weights(loaded.dw1_w, kDw1Count);
    read_weights(loaded.pw1_w, kPw1Count);
    read_f32(loaded.pw1_b, kHidChannels);
    read_weights(loaded.dw2_w, kDw2Count);
    read_weights(loaded.pw2_w, kPw2Count);
    read_f32(loaded.pw2_b, kHidChannels);
    read_weights(loaded.pw3_w, kPw3Count);
    read_f32(loaded.pw3_b, kOutChannels);

    // Zero unused output padding rows 11..15 defensively.
    for (int r = 11; r < kOutChannels; ++r) {
        loaded.pw3_b[r] = 0.f;
        for (int c = 0; c < kHidChannels; ++c) loaded.pw3_w[r * kHidChannels + c] = 0.f;
    }

    out = loaded;
    return true;
}

inline bool load_weights_from_env_or_default(
    KpcnWeights& out,
    const char* env_name = "ACG_KPCN_WEIGHTS",
    bool* loaded_from_file = nullptr,
    std::string* err = nullptr) {
    if (loaded_from_file) *loaded_from_file = false;
    const char* env_path = (env_name && *env_name) ? std::getenv(env_name) : nullptr;
    if (env_path && *env_path) {
        if (load_weights_file(env_path, out, err)) {
            if (loaded_from_file) *loaded_from_file = true;
            return true;
        }
        init_default_weights(out);
        return false;
    }
    init_default_weights(out);
    return true;
}

// ---- Exact PTX mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 primitive ----
//
// Fragment register-to-matrix mapping (NVIDIA PTX ISA 8.x, Section 9.7.14.5.5):
//   lane = threadIdx.x & 31, groupID g = lane >> 2 (0..7), t = lane & 3 (0..3):
//   A (16x16 row-major FP16, 4 uint32 half2 regs):
//     a0 = {A[g,     2t],   A[g,     2t+1]}
//     a1 = {A[g + 8, 2t],   A[g + 8, 2t+1]}
//     a2 = {A[g,     2t+8], A[g,     2t+9]}
//     a3 = {A[g + 8, 2t+8], A[g + 8, 2t+9]}
//   B (16x8 col-major FP16, 2 uint32 half2 regs):
//     b0 = {B[2t,     g], B[2t + 1, g]}
//     b1 = {B[2t + 8, g], B[2t + 9, g]}
//   C, D (16x8 row-major FP32, 4 float regs):
//     d0 = D[g,     2t],   d1 = D[g,     2t + 1]
//     d2 = D[g + 8, 2t],   d3 = D[g + 8, 2t + 1]

#ifdef __CUDACC__
__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    // Exact warp-shuffle fallback for pre-Ampere GPUs (< sm_80) with identical fragment contract.
    const unsigned mask = 0xffffffffu;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int g = lane >> 2;
    const int t = lane & 3;
    float acc0 = c0, acc1 = c1, acc2 = c2, acc3 = c3;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src_a  = (g << 2) | s;
        const int src_b0 = (t << 3) | s;
        const int src_b1 = (t << 3) | 4 | s;
        const std::uint32_t ra0 = __shfl_sync(mask, a0, src_a);
        const std::uint32_t ra1 = __shfl_sync(mask, a1, src_a);
        const std::uint32_t ra2 = __shfl_sync(mask, a2, src_a);
        const std::uint32_t ra3 = __shfl_sync(mask, a3, src_a);
        const std::uint32_t rb00 = __shfl_sync(mask, b0, src_b0);
        const std::uint32_t rb01 = __shfl_sync(mask, b1, src_b0);
        const std::uint32_t rb10 = __shfl_sync(mask, b0, src_b1);
        const std::uint32_t rb11 = __shfl_sync(mask, b1, src_b1);
        float a00, a01, a10, a11, a20, a21, a30, a31;
        float b00l, b00h, b01l, b01h, b10l, b10h, b11l, b11h;
        unpack_h2_to_f32x2(ra0, a00, a01);
        unpack_h2_to_f32x2(ra1, a10, a11);
        unpack_h2_to_f32x2(ra2, a20, a21);
        unpack_h2_to_f32x2(ra3, a30, a31);
        unpack_h2_to_f32x2(rb00, b00l, b00h);
        unpack_h2_to_f32x2(rb01, b01l, b01h);
        unpack_h2_to_f32x2(rb10, b10l, b10h);
        unpack_h2_to_f32x2(rb11, b11l, b11h);
        acc0 += a00 * b00l + a01 * b00h + a20 * b01l + a21 * b01h;
        acc1 += a00 * b10l + a01 * b10h + a20 * b11l + a21 * b11h;
        acc2 += a10 * b00l + a11 * b00h + a30 * b01l + a31 * b01h;
        acc3 += a10 * b10l + a11 * b10h + a30 * b11l + a31 * b11h;
    }
    d0 = acc0; d1 = acc1; d2 = acc2; d3 = acc3;
#endif
}
#endif // __CUDACC__

// Host-side 32-lane exact warp emulator of mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
// for unit-testing fragment packing, SMEM swizzling, and register chaining on CPU.
inline void mma_m16n8k16_f16_f32_warp_emu(
    float d[32][4],
    const std::uint32_t a[32][4],
    const std::uint32_t b[32][2],
    const float c[32][4]) noexcept {
    float A[16][16]{};
    float B[16][8]{};
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        unpack_h2_to_f32x2(a[lane][0], A[g][2 * t],     A[g][2 * t + 1]);
        unpack_h2_to_f32x2(a[lane][1], A[g + 8][2 * t], A[g + 8][2 * t + 1]);
        unpack_h2_to_f32x2(a[lane][2], A[g][2 * t + 8], A[g][2 * t + 9]);
        unpack_h2_to_f32x2(a[lane][3], A[g + 8][2 * t + 8], A[g + 8][2 * t + 9]);
        unpack_h2_to_f32x2(b[lane][0], B[2 * t][g],     B[2 * t + 1][g]);
        unpack_h2_to_f32x2(b[lane][1], B[2 * t + 8][g], B[2 * t + 9][g]);
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        float acc[4] = {c[lane][0], c[lane][1], c[lane][2], c[lane][3]};
        for (int k = 0; k < 16; ++k) {
            acc[0] += A[g][k]     * B[k][2 * t];
            acc[1] += A[g][k]     * B[k][2 * t + 1];
            acc[2] += A[g + 8][k] * B[k][2 * t];
            acc[3] += A[g + 8][k] * B[k][2 * t + 1];
        }
        d[lane][0] = acc[0];
        d[lane][1] = acc[1];
        d[lane][2] = acc[2];
        d[lane][3] = acc[3];
    }
}

// ---- Intermediate buffers & kernel parameter blocks ----

struct alignas(16) KpcnTmpH {
    float r, g, b, pad;
};
static_assert(sizeof(KpcnTmpH) == 16 && std::is_trivially_copyable_v<KpcnTmpH>,
              "KpcnTmpH must be 16-byte trivially copyable");

struct alignas(16) KpcnVertWeights {
    std::uint16_t wv[5];
    std::uint16_t alpha;
    std::uint16_t pad[2];
};
static_assert(sizeof(KpcnVertWeights) == 16 && std::is_trivially_copyable_v<KpcnVertWeights>,
              "KpcnVertWeights must be 16-byte trivially copyable");

// High-level frame input descriptor for CudaKpcnState::process and kpcn_eval_cpu_ref.
// Supply exactly one of irrad32, irrad16, or irrad_rgb3 (demodulated post-SVGF irradiance).
struct KpcnFrameInputs {
    const acg_svgf::AtrousColor* irrad32 = nullptr;       // GpuWorkingColor<false>
    const acg_svgf_cuda::GpuColor16* irrad16 = nullptr;   // GpuWorkingColor<true>
    const float* irrad_rgb3 = nullptr;                    // optional 3*w*h demodulated linear RGB
    const acg_svgf::GBufferPixel* gbuf = nullptr;         // required
    const acg_svgf::HistoryPixel* hist = nullptr;         // optional (provides history_len & m1/m2 variance fallback)
    const float* var_luma = nullptr;                      // optional (overrides m2 - m1^2)
    const acg_svgf::DirectHist* direct_hist = nullptr;    // optional (added on direct-split pixels at remod)
    const std::uint8_t* disocclude = nullptr;             // optional (wake & geo-uncover flags)
    const float* additive_rgb = nullptr;                  // optional (planar caustics / glass core direct, untouched)
    unsigned char* out_rgb8 = nullptr;                    // optional fused remod + Reinhard/sRGB output
    float* out_linear_rgb = nullptr;                      // optional fused remod HDR output (used if out_rgb8 == nullptr)
    acg_svgf::AtrousColor* out_irrad32 = nullptr;         // optional in-place demodulated FP32 writeback (active px only)
    acg_svgf_cuda::GpuColor16* out_irrad16 = nullptr;     // optional in-place demodulated FP16 writeback (active px only)
    std::uint32_t direct_mid_mask = 1u;                   // matches CudaSvgfParams::direct_mid_mask
    std::uint8_t direct_timber_top_only = 0u;             // matches CudaSvgfParams::direct_timber_top_only (0/1/2)
    bool use_fp16_albedo = false;                         // optional FP16 albedo rounding on remod
};

struct alignas(16) KpcnParams {
    const acg_svgf::AtrousColor* irrad32 = nullptr;
    const acg_svgf_cuda::GpuColor16* irrad16 = nullptr;
    const float* irrad_rgb3 = nullptr;
    const acg_svgf::GBufferPixel* gbuf = nullptr;
    const acg_svgf::HistoryPixel* hist = nullptr;
    const float* var_luma = nullptr;
    const acg_svgf::DirectHist* direct_hist = nullptr;
    const std::uint8_t* disocclude = nullptr;
    const float* additive_rgb = nullptr;
    const acg_svgf::AtrousColor* prev_kpcn = nullptr;
    const std::int16_t* prev_mesh_id = nullptr;
    acg_svgf::AtrousColor* next_kpcn = nullptr;
    std::int16_t* next_mesh_id = nullptr;
    KpcnTmpH* tmp_h = nullptr;
    KpcnVertWeights* vert_weights = nullptr;
    const KpcnDeviceWeights* weights = nullptr;
    unsigned char* out_rgb8 = nullptr;
    float* out_linear_rgb = nullptr;
    acg_svgf::AtrousColor* out_irrad32 = nullptr;
    acg_svgf_cuda::GpuColor16* out_irrad16 = nullptr;

    int w = 0;
    int h = 0;
    std::uint32_t direct_mid_mask = 1u;
    std::uint8_t has_prev = 0u;
    std::uint8_t direct_timber_top_only = 0u;
    std::uint8_t use_fp16_albedo = 0u;
    std::uint8_t pad0 = 0u;
};
static_assert(std::is_trivially_copyable_v<KpcnParams> &&
              sizeof(KpcnParams) % 16 == 0 &&
              sizeof(KpcnParams) <= 4096,
              "KpcnParams must be trivially copyable, 16-byte aligned, and <= 4096 bytes");

// ---- Shared ACG_HD eligibility, feature extraction, and output head helpers ----

ACG_HD ACG_ALWAYS_INLINE bool is_kpcn_active(const acg_svgf::GBufferPixel& gb) noexcept {
    // Strictly exclude glass, miss/background (< 0), emissive EdgeLamp/Halo/Lamp (29, 30, 31),
    // and all billiard balls (>= 100).
    return (gb.is_glass == 0u && gb.mesh_id >= 0 && gb.mesh_id < 29);
}

ACG_HD ACG_ALWAYS_INLINE bool is_kpcn_prev_valid(const KpcnParams& p, std::size_t idx,
                                                 std::int16_t mid) noexcept {
    if (p.has_prev == 0u || p.prev_kpcn == nullptr) return false;
    if (p.prev_mesh_id != nullptr && p.prev_mesh_id[idx] != mid) return false;
    if (p.disocclude != nullptr && (p.disocclude[idx] & acg_svgf::kDisGeoUncover) != 0u) return false;
    return true;
}

ACG_HD ACG_ALWAYS_INLINE void load_irrad_rgb(const KpcnParams& p, std::size_t idx,
                                             float& r, float& g, float& b) noexcept {
    if (p.irrad16 != nullptr) {
        const acg_svgf::AtrousColor c = acg_svgf_cuda::unpack_gpu_color(p.irrad16[idx]);
        r = c.r; g = c.g; b = c.b;
    } else if (p.irrad32 != nullptr) {
        const acg_svgf::AtrousColor c = p.irrad32[idx];
        r = c.r; g = c.g; b = c.b;
    } else if (p.irrad_rgb3 != nullptr) {
        r = p.irrad_rgb3[3 * idx + 0];
        g = p.irrad_rgb3[3 * idx + 1];
        b = p.irrad_rgb3[3 * idx + 2];
    } else {
        r = 0.f; g = 0.f; b = 0.f;
    }
}

// Extract the exact 16-channel feature vector per pixel (aligned to k=16):
//   [0..2]  log1p(clamp(irrad_rgb, 0, 1000))
//   [3]     log1p(clamp(var_luma,  0, 1000))
//   [4..6]  log1p(clamp(prev_rgb,  0, 1000))  (falls back to irrad_rgb when !prev_valid)
//   [7]     clamp(hist_len, 0, 64) / 64.0f
//   [8..10] log1p(clamp(direct_rgb, 0, 1000))
//   [11..13] clamp(nx, ny, nz, -1, 1)
//   [14]    depth / (1.0f + depth)  for finite depth > 0, else 0.0f
//   [15]    wake_flag (1.0f if wake/uncover/edge-penumbra bit set, else 0.0f)
ACG_HD ACG_ALWAYS_INLINE void extract_kpcn_features(const KpcnParams& p, int gx, int gy,
                                                    float feat[kInChannels]) noexcept {
    const std::size_t idx = static_cast<std::size_t>(gy) * static_cast<std::size_t>(p.w) +
                            static_cast<std::size_t>(gx);
    const acg_svgf::GBufferPixel gb = p.gbuf[idx];
    const std::int16_t mid = gb.mesh_id;

    float ir = 0.f, ig = 0.f, ib = 0.f;
    load_irrad_rgb(p, idx, ir, ig, ib);

    float vl = 0.f;
    float hlen = 0.f;
    if (p.hist != nullptr) {
        const acg_svgf::HistoryPixel hp = p.hist[idx];
        hlen = kpcn_isfinite(hp.history_len) ? kpcn_clamp(hp.history_len, 0.f, 64.f) : 0.f;
        if (p.var_luma == nullptr) {
            const float v = hp.m2 - hp.m1 * hp.m1;
            vl = (kpcn_isfinite(v) && v > 0.f) ? v : 0.f;
        }
    }
    if (p.var_luma != nullptr) {
        const float v = p.var_luma[idx];
        vl = (kpcn_isfinite(v) && v > 0.f) ? v : 0.f;
    }

    float pr = ir, pg = ig, pb = ib;
    if (is_kpcn_active(gb) && is_kpcn_prev_valid(p, idx, mid)) {
        const acg_svgf::AtrousColor pc = p.prev_kpcn[idx];
        pr = pc.r; pg = pc.g; pb = pc.b;
    }

    float dr = 0.f, dg = 0.f, db = 0.f;
    if (p.direct_hist != nullptr &&
        acg_svgf_cuda::gpu_is_direct_px(mid, gb.ny, p.direct_hist,
                                        p.direct_mid_mask, p.direct_timber_top_only)) {
        const acg_svgf::DirectHist dh = p.direct_hist[idx];
        dr = dh.r; dg = dh.g; db = dh.b;
    }

    const float nx = kpcn_isfinite(gb.nx) ? kpcn_clamp(gb.nx, -1.f, 1.f) : 0.f;
    const float ny = kpcn_isfinite(gb.ny) ? kpcn_clamp(gb.ny, -1.f, 1.f) : 0.f;
    const float nz = kpcn_isfinite(gb.nz) ? kpcn_clamp(gb.nz, -1.f, 1.f) : 0.f;
    const float dep_raw = (kpcn_isfinite(gb.depth) && gb.depth > 0.f)
                              ? kpcn_min(gb.depth, 1000.f) : 0.f;
    const float depth_norm = dep_raw / (1.0f + dep_raw);

    constexpr std::uint8_t kWakeBits = static_cast<std::uint8_t>(
        acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover | acg_svgf::kDisWakeEdgePen);
    const float wake_flag =
        (p.disocclude != nullptr && (p.disocclude[idx] & kWakeBits) != 0u) ? 1.0f : 0.0f;

    feat[0]  = kpcn_log1p_safe(ir);
    feat[1]  = kpcn_log1p_safe(ig);
    feat[2]  = kpcn_log1p_safe(ib);
    feat[3]  = kpcn_log1p_safe(vl);
    feat[4]  = kpcn_log1p_safe(pr);
    feat[5]  = kpcn_log1p_safe(pg);
    feat[6]  = kpcn_log1p_safe(pb);
    feat[7]  = hlen * (1.0f / 64.0f);
    feat[8]  = kpcn_log1p_safe(dr);
    feat[9]  = kpcn_log1p_safe(dg);
    feat[10] = kpcn_log1p_safe(db);
    feat[11] = nx;
    feat[12] = ny;
    feat[13] = nz;
    feat[14] = depth_norm;
    feat[15] = wake_flag;
}

ACG_HD ACG_ALWAYS_INLINE void compute_kpcn_heads(const float logits[11],
                                                 float wh[5], float wv[5], float& alpha) noexcept {
    // Numerically stable softmax on channels 0..4 (horizontal kernel).
    float mh = logits[0];
    #pragma unroll
    for (int k = 1; k < 5; ++k) mh = kpcn_max(mh, logits[k]);
    float sh = 0.f;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        const float e = expf(kpcn_clamp(logits[k] - mh, -40.f, 0.f));
        wh[k] = e;
        sh += e;
    }
    const float inv_sh = (sh > 1e-12f) ? (1.0f / sh) : 0.2f;
    #pragma unroll
    for (int k = 0; k < 5; ++k) wh[k] *= inv_sh;

    // Numerically stable softmax on channels 5..9 (vertical kernel).
    float mv = logits[5];
    #pragma unroll
    for (int k = 1; k < 5; ++k) mv = kpcn_max(mv, logits[5 + k]);
    float sv = 0.f;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        const float e = expf(kpcn_clamp(logits[5 + k] - mv, -40.f, 0.f));
        wv[k] = e;
        sv += e;
    }
    const float inv_sv = (sv > 1e-12f) ? (1.0f / sv) : 0.2f;
    #pragma unroll
    for (int k = 0; k < 5; ++k) wv[k] *= inv_sv;

    // Sigmoid temporal blend alpha in [0.05, 1.0].
    const float za = kpcn_clamp(logits[10], -30.f, 30.f);
    const float sig = 1.0f / (1.0f + expf(-za));
    alpha = kAlphaMin + kAlphaSpan * sig;
}

ACG_HD ACG_ALWAYS_INLINE void apply_kpcn_remod_pixel(
    const KpcnParams& p, std::size_t idx, const acg_svgf::GBufferPixel& gb,
    float irrad_r, float irrad_g, float irrad_b) noexcept {
    if (p.out_rgb8 == nullptr && p.out_linear_rgb == nullptr) return;
    float out_r = irrad_r, out_g = irrad_g, out_b = irrad_b;
    if (gb.demodulate) {
        if (p.use_fp16_albedo != 0u) {
            out_r *= acg_svgf_cuda::gpu_round_fp16_clamped(gb.ar);
            out_g *= acg_svgf_cuda::gpu_round_fp16_clamped(gb.ag);
            out_b *= acg_svgf_cuda::gpu_round_fp16_clamped(gb.ab);
        } else {
            out_r *= gb.ar;
            out_g *= gb.ag;
            out_b *= gb.ab;
        }
    }
    if (p.direct_hist != nullptr &&
        acg_svgf_cuda::gpu_is_direct_px(gb.mesh_id, gb.ny, p.direct_hist,
                                        p.direct_mid_mask, p.direct_timber_top_only)) {
        const acg_svgf::DirectHist dh = p.direct_hist[idx];
        out_r += dh.r;
        out_g += dh.g;
        out_b += dh.b;
    }
    if (p.additive_rgb != nullptr) {
        out_r += p.additive_rgb[3 * idx + 0];
        out_g += p.additive_rgb[3 * idx + 1];
        out_b += p.additive_rgb[3 * idx + 2];
    }
    if (p.out_rgb8 != nullptr) {
        p.out_rgb8[3 * idx + 0] = acg_svgf_cuda::gpu_display_byte(out_r);
        p.out_rgb8[3 * idx + 1] = acg_svgf_cuda::gpu_display_byte(out_g);
        p.out_rgb8[3 * idx + 2] = acg_svgf_cuda::gpu_display_byte(out_b);
    } else if (p.out_linear_rgb != nullptr) {
        p.out_linear_rgb[3 * idx + 0] = out_r;
        p.out_linear_rgb[3 * idx + 1] = out_g;
        p.out_linear_rgb[3 * idx + 2] = out_b;
    }
}

// ---- Hopper sm_90 Tensor Core CUDA kernels ----

#ifdef __CUDACC__

// Kernel 1: Fused Feature Extract + DW1(3x3,16) + PW1(16->32 mma.m16n8k16 + ReLU)
//         + DW2(3x3,32) + Register-Chained [PW2(32->32 mma + skip + ReLU) -> PW3(32->16 mma)]
//         + Softmax/Sigmoid + Mesh-Masked 5-Tap Horizontal Apply.
// Static SMEM: 8,192 + 6,144 + 12,288 = 26,624 bytes (26.0 KB <= 32 KB).
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void kpcn_sm90_predict_apply_h_kernel(const ACG_GRID_CONSTANT KpcnParams p) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const int tile_x0 = static_cast<int>(blockIdx.x) * kTileW;
    const int tile_y0 = static_cast<int>(blockIdx.y) * kTileH;
    const int lx = tid & 15;     // 0..15
    const int ly = tid >> 4;     // 0..7
    const int out_x = tile_x0 + lx;
    const int out_y = tile_y0 + ly;
    const bool out_in_bounds = (out_x < p.w && out_y < p.h);

    bool out_active = false;
    std::int16_t out_mid = -1;
    if (out_in_bounds) {
        const std::size_t out_idx = static_cast<std::size_t>(out_y) * static_cast<std::size_t>(p.w) +
                                    static_cast<std::size_t>(out_x);
        const acg_svgf::GBufferPixel gb = p.gbuf[out_idx];
        out_mid = gb.mesh_id;
        out_active = is_kpcn_active(gb);
    }

    // Fast CTA early-exit when 100% of the 16x8 output tile is bypassed (sky / balls / glass).
    if (!__syncthreads_or(out_active ? 1 : 0)) {
        return;
    }

    union alignas(16) SharedBufA {
        std::uint32_t in_feat[kInPx][8];   // 240 * 32B = 7,680 B
        std::uint32_t dw2_out[kOutPx][16]; // 128 * 64B = 8,192 B
    };
    union alignas(16) SharedBufB {
        std::uint32_t dw1_out[kL1Pad][8];  // 192 * 32B = 6,144 B
        float logits[kOutPx][12];          // 128 * 48B = 6,144 B
    };
    __shared__ SharedBufA s_a;
    __shared__ SharedBufB s_b;
    alignas(16) __shared__ std::uint32_t s_h1[kL1Pad][16]; // 192 * 64B = 12,288 B

    const KpcnDeviceWeights* __restrict__ w = p.weights;

    // ---- Phase 1: Cooperative load 20x12 input feature halo into s_a.in_feat ----
    for (int idx = tid; idx < kInPx; idx += 128) {
        const int iy = idx / kInW;
        const int ix = idx - iy * kInW;
        const int gx = kpcn_clamp_i(tile_x0 + ix - 2, 0, p.w - 1);
        const int gy = kpcn_clamp_i(tile_y0 + iy - 2, 0, p.h - 1);
        float feat[kInChannels];
        extract_kpcn_features(p, gx, gy, feat);
        #pragma unroll
        for (int cp = 0; cp < 8; ++cp) {
            s_a.in_feat[idx][cp] = pack_f32x2_to_h2_bits(feat[2 * cp], feat[2 * cp + 1]);
        }
    }
    __syncthreads();

    // ---- Phase 2A: Layer 1 Depthwise 3x3 (16 ch, replicate-border exact) -> s_b.dw1_out ----
    for (int idx = tid; idx < kL1Pad; idx += 128) {
        if (idx >= kL1Px) {
            #pragma unroll
            for (int cp = 0; cp < 8; ++cp) s_b.dw1_out[idx][cp] = 0u;
            continue;
        }
        const int l1_y = idx / kL1W;
        const int l1_x = idx - l1_y * kL1W;
        const int raw_gx = tile_x0 + l1_x - 1;
        const int raw_gy = tile_y0 + l1_y - 1;
        const int cl_x = l1_x + (kpcn_clamp_i(raw_gx, 0, p.w - 1) - raw_gx);
        const int cl_y = l1_y + (kpcn_clamp_i(raw_gy, 0, p.h - 1) - raw_gy);
        const int cx = cl_x + 1;
        const int cy = cl_y + 1;

        #pragma unroll 1
        for (int cp = 0; cp < 8; ++cp) {
            const int c0 = 2 * cp;
            const int c1 = c0 + 1;
            float acc0 = 0.f, acc1 = 0.f;
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                const int row_base = (cy + dy) * kInW + cx;
                const int ky_off = (dy + 1) * 3;
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    const int k = ky_off + (dx + 1);
                    float f0, f1;
                    unpack_h2_to_f32x2(s_a.in_feat[row_base + dx][cp], f0, f1);
                    acc0 = fmaf(f0, w->dw1_w[c0 * 9 + k], acc0);
                    acc1 = fmaf(f1, w->dw1_w[c1 * 9 + k], acc1);
                }
            }
            s_b.dw1_out[idx][swiz16(idx, cp)] = pack_f32x2_to_h2_bits(acc0, acc1);
        }
    }
    __syncthreads();

    // ---- Phase 2B: Layer 1 Pointwise 1x1 (16 -> 32) via mma.sync.m16n8k16 + ReLU -> s_h1 ----
    // 192 rows = 12 m16 tiles -> 3 m-tiles per warp.
    for (int m_tile = warp; m_tile < 12; m_tile += 4) {
        const int m_base = m_tile * 16;
        const int r0 = m_base + g;
        const int r1 = m_base + g + 8;
        const std::uint32_t a0 = s_b.dw1_out[r0][swiz16(r0, t)];
        const std::uint32_t a1 = s_b.dw1_out[r1][swiz16(r1, t)];
        const std::uint32_t a2 = s_b.dw1_out[r0][swiz16(r0, t + 4)];
        const std::uint32_t a3 = s_b.dw1_out[r1][swiz16(r1, t + 4)];

        #pragma unroll 1
        for (int n_blk = 0; n_blk < 4; ++n_blk) {
            const int n_base = n_blk * 8;
            const int w_row = n_base + g;
            const std::uint32_t b0 = w->pw1_w_h2[w_row * 8 + t];
            const std::uint32_t b1 = w->pw1_w_h2[w_row * 8 + t + 4];
            const float bias0 = w->pw1_b[n_base + 2 * t];
            const float bias1 = w->pw1_b[n_base + 2 * t + 1];
            float d0 = bias0, d1 = bias1, d2 = bias0, d3 = bias1;
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            d0 = d0 > 0.f ? d0 : 0.f;
            d1 = d1 > 0.f ? d1 : 0.f;
            d2 = d2 > 0.f ? d2 : 0.f;
            d3 = d3 > 0.f ? d3 : 0.f;
            const int col_h2 = n_blk * 4 + t;
            s_h1[r0][swiz32(r0, col_h2)] = pack_f32x2_to_h2_bits(d0, d1);
            s_h1[r1][swiz32(r1, col_h2)] = pack_f32x2_to_h2_bits(d2, d3);
        }
    }
    __syncthreads();

    // ---- Phase 3: Layer 2 Depthwise 3x3 (32 ch) -> s_a.dw2_out (1 thread per output pixel) ----
    {
        const int cx = lx + 1;
        const int cy = ly + 1;
        #pragma unroll 1
        for (int cp = 0; cp < 16; ++cp) {
            const int c0 = 2 * cp;
            const int c1 = c0 + 1;
            float acc0 = 0.f, acc1 = 0.f;
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                const int row_base = (cy + dy) * kL1W + cx;
                const int ky_off = (dy + 1) * 3;
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    const int k = ky_off + (dx + 1);
                    const int h1_row = row_base + dx;
                    float f0, f1;
                    unpack_h2_to_f32x2(s_h1[h1_row][swiz32(h1_row, cp)], f0, f1);
                    acc0 = fmaf(f0, w->dw2_w[c0 * 9 + k], acc0);
                    acc1 = fmaf(f1, w->dw2_w[c1 * 9 + k], acc1);
                }
            }
            s_a.dw2_out[tid][swiz32(tid, cp)] = pack_f32x2_to_h2_bits(acc0, acc1);
        }
    }
    __syncthreads();

    // ---- Phase 4: Fused Register-Chained Layer 2 PW (32->32 + skip + ReLU) + Layer 3 PW (32->16) ----
    // 128 output pixels = 8 m16 tiles -> 2 m-tiles per warp.
    // D fragments of adjacent Layer-2 n_blks pack directly into Layer-3 A fragments with 0 SMEM traffic!
    for (int m_tile = warp; m_tile < 8; m_tile += 4) {
        const int m_base = m_tile * 16;
        const int r0 = m_base + g;
        const int r1 = m_base + g + 8;
        const int h1_r0 = ((r0 >> 4) + 1) * kL1W + ((r0 & 15) + 1);
        const int h1_r1 = ((r1 >> 4) + 1) * kL1W + ((r1 & 15) + 1);

        const std::uint32_t a2_00 = s_a.dw2_out[r0][swiz32(r0, t)];
        const std::uint32_t a2_01 = s_a.dw2_out[r1][swiz32(r1, t)];
        const std::uint32_t a2_02 = s_a.dw2_out[r0][swiz32(r0, t + 4)];
        const std::uint32_t a2_03 = s_a.dw2_out[r1][swiz32(r1, t + 4)];
        const std::uint32_t a2_10 = s_a.dw2_out[r0][swiz32(r0, t + 8)];
        const std::uint32_t a2_11 = s_a.dw2_out[r1][swiz32(r1, t + 8)];
        const std::uint32_t a2_12 = s_a.dw2_out[r0][swiz32(r0, t + 12)];
        const std::uint32_t a2_13 = s_a.dw2_out[r1][swiz32(r1, t + 12)];

        float z0_0 = w->pw3_b[2 * t];
        float z0_1 = w->pw3_b[2 * t + 1];
        float z0_2 = z0_0, z0_3 = z0_1;
        float z1_0 = w->pw3_b[8 + 2 * t];
        float z1_1 = w->pw3_b[8 + 2 * t + 1];
        float z1_2 = z1_0, z1_3 = z1_1;

        #pragma unroll
        for (int k3_blk = 0; k3_blk < 2; ++k3_blk) {
            // Even n_blk of Layer 2 -> channels [16*k3_blk + 0 .. +7]
            std::uint32_t a3_0, a3_1, a3_2, a3_3;
            {
                const int n_blk = 2 * k3_blk;
                const int n_base = n_blk * 8;
                float s0_lo, s0_hi, s1_lo, s1_hi;
                unpack_h2_to_f32x2(s_h1[h1_r0][swiz32(h1_r0, n_blk * 4 + t)], s0_lo, s0_hi);
                unpack_h2_to_f32x2(s_h1[h1_r1][swiz32(h1_r1, n_blk * 4 + t)], s1_lo, s1_hi);
                const float b2_0 = w->pw2_b[n_base + 2 * t];
                const float b2_1 = w->pw2_b[n_base + 2 * t + 1];
                float d0 = b2_0 + s0_lo, d1 = b2_1 + s0_hi;
                float d2 = b2_0 + s1_lo, d3 = b2_1 + s1_hi;

                const int w_row = n_base + g;
                mma_m16n8k16_f16_f32(
                    d0, d1, d2, d3, a2_00, a2_01, a2_02, a2_03,
                    w->pw2_w_h2[w_row * 16 + t], w->pw2_w_h2[w_row * 16 + t + 4],
                    d0, d1, d2, d3);
                mma_m16n8k16_f16_f32(
                    d0, d1, d2, d3, a2_10, a2_11, a2_12, a2_13,
                    w->pw2_w_h2[w_row * 16 + 8 + t], w->pw2_w_h2[w_row * 16 + 12 + t],
                    d0, d1, d2, d3);

                d0 = d0 > 0.f ? d0 : 0.f;
                d1 = d1 > 0.f ? d1 : 0.f;
                d2 = d2 > 0.f ? d2 : 0.f;
                d3 = d3 > 0.f ? d3 : 0.f;
                a3_0 = pack_f32x2_to_h2_bits(d0, d1);
                a3_1 = pack_f32x2_to_h2_bits(d2, d3);
            }
            // Odd n_blk of Layer 2 -> channels [16*k3_blk + 8 .. +15]
            {
                const int n_blk = 2 * k3_blk + 1;
                const int n_base = n_blk * 8;
                float s0_lo, s0_hi, s1_lo, s1_hi;
                unpack_h2_to_f32x2(s_h1[h1_r0][swiz32(h1_r0, n_blk * 4 + t)], s0_lo, s0_hi);
                unpack_h2_to_f32x2(s_h1[h1_r1][swiz32(h1_r1, n_blk * 4 + t)], s1_lo, s1_hi);
                const float b2_0 = w->pw2_b[n_base + 2 * t];
                const float b2_1 = w->pw2_b[n_base + 2 * t + 1];
                float d0 = b2_0 + s0_lo, d1 = b2_1 + s0_hi;
                float d2 = b2_0 + s1_lo, d3 = b2_1 + s1_hi;

                const int w_row = n_base + g;
                mma_m16n8k16_f16_f32(
                    d0, d1, d2, d3, a2_00, a2_01, a2_02, a2_03,
                    w->pw2_w_h2[w_row * 16 + t], w->pw2_w_h2[w_row * 16 + t + 4],
                    d0, d1, d2, d3);
                mma_m16n8k16_f16_f32(
                    d0, d1, d2, d3, a2_10, a2_11, a2_12, a2_13,
                    w->pw2_w_h2[w_row * 16 + 8 + t], w->pw2_w_h2[w_row * 16 + 12 + t],
                    d0, d1, d2, d3);

                d0 = d0 > 0.f ? d0 : 0.f;
                d1 = d1 > 0.f ? d1 : 0.f;
                d2 = d2 > 0.f ? d2 : 0.f;
                d3 = d3 > 0.f ? d3 : 0.f;
                a3_2 = pack_f32x2_to_h2_bits(d0, d1);
                a3_3 = pack_f32x2_to_h2_bits(d2, d3);
            }

            // Layer 3 PW (32 -> 16) n_blk=0 (ch 0..7) and n_blk=1 (ch 8..15)
            const int k3_h2 = k3_blk * 8;
            mma_m16n8k16_f16_f32(
                z0_0, z0_1, z0_2, z0_3, a3_0, a3_1, a3_2, a3_3,
                w->pw3_w_h2[g * 16 + k3_h2 + t], w->pw3_w_h2[g * 16 + k3_h2 + t + 4],
                z0_0, z0_1, z0_2, z0_3);
            mma_m16n8k16_f16_f32(
                z1_0, z1_1, z1_2, z1_3, a3_0, a3_1, a3_2, a3_3,
                w->pw3_w_h2[(8 + g) * 16 + k3_h2 + t], w->pw3_w_h2[(8 + g) * 16 + k3_h2 + t + 4],
                z1_0, z1_1, z1_2, z1_3);
        }

        s_b.logits[r0][2 * t]     = z0_0;
        s_b.logits[r0][2 * t + 1] = z0_1;
        s_b.logits[r1][2 * t]     = z0_2;
        s_b.logits[r1][2 * t + 1] = z0_3;
        if (t == 0) {
            s_b.logits[r0][8] = z1_0;
            s_b.logits[r0][9] = z1_1;
            s_b.logits[r1][8] = z1_2;
            s_b.logits[r1][9] = z1_3;
        } else if (t == 1) {
            s_b.logits[r0][10] = z1_0;
            s_b.logits[r1][10] = z1_2;
        }
    }
    __syncthreads();

    // ---- Phase 5: Softmax / Sigmoid + Mesh-Masked 5-Tap Horizontal Apply ----
    if (!out_active) return;

    float logits[11];
    #pragma unroll
    for (int k = 0; k < 11; ++k) logits[k] = s_b.logits[tid][k];

    float wh[5], wv[5], alpha = 1.f;
    compute_kpcn_heads(logits, wh, wv, alpha);

    const std::size_t row_off = static_cast<std::size_t>(out_y) * static_cast<std::size_t>(p.w);
    const std::size_t out_idx = row_off + static_cast<std::size_t>(out_x);

    float sum_r = 0.f, sum_g = 0.f, sum_b = 0.f, sum_w = 0.f;
    float cr = 0.f, cg = 0.f, cb = 0.f;
    #pragma unroll
    for (int k = 0; k < kKernelTaps; ++k) {
        const int nx = out_x + (k - kKernelRadius);
        if (nx < 0 || nx >= p.w) continue;
        const std::size_t ni = row_off + static_cast<std::size_t>(nx);
        if (k != kKernelRadius) {
            const acg_svgf::GBufferPixel ngb = p.gbuf[ni];
            if (ngb.is_glass != 0u || ngb.mesh_id != out_mid) continue;
        }
        float nr = 0.f, ng = 0.f, nb = 0.f;
        load_irrad_rgb(p, ni, nr, ng, nb);
        if (k == kKernelRadius) { cr = nr; cg = ng; cb = nb; }
        const float wk = wh[k];
        sum_r = fmaf(wk, nr, sum_r);
        sum_g = fmaf(wk, ng, sum_g);
        sum_b = fmaf(wk, nb, sum_b);
        sum_w += wk;
    }
    const bool valid_sum = (sum_w > 1e-8f);
    const float inv_w = valid_sum ? (1.0f / sum_w) : 0.f;
    const KpcnTmpH th{
        valid_sum ? (sum_r * inv_w) : cr,
        valid_sum ? (sum_g * inv_w) : cg,
        valid_sum ? (sum_b * inv_w) : cb,
        0.f
    };
    p.tmp_h[out_idx] = th;

    KpcnVertWeights vw{};
    #pragma unroll
    for (int k = 0; k < 5; ++k) vw.wv[k] = float_to_fp16_rn(wv[k]);
    vw.alpha = float_to_fp16_rn(alpha);
    vw.pad[0] = 0u;
    vw.pad[1] = 0u;
    p.vert_weights[out_idx] = vw;
}

// Kernel 2: Mesh-Masked 5-Tap Vertical Apply + Temporal Blend + Optional Fused Remodulation & Tonemap.
// Strictly bypasses glass, background/miss, and balls (is_glass != 0 || mid < 0 || mid >= 100) bit-exact.
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void kpcn_sm90_apply_v_remod_kernel(const ACG_GRID_CONSTANT KpcnParams p) {
    const int tid = static_cast<int>(threadIdx.x);
    const int x = static_cast<int>(blockIdx.x) * kTileW + (tid & 15);
    const int y = static_cast<int>(blockIdx.y) * kTileH + (tid >> 4);
    if (x >= p.w || y >= p.h) return;

    const std::size_t sw = static_cast<std::size_t>(p.w);
    const std::size_t idx = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(x);
    const acg_svgf::GBufferPixel gb = p.gbuf[idx];
    const std::int16_t mid = gb.mesh_id;

    float out_ir = 0.f, out_ig = 0.f, out_ib = 0.f;
    if (!is_kpcn_active(gb)) {
        // 100% untouched bypass for glass, miss/sky, and opaque balls.
        load_irrad_rgb(p, idx, out_ir, out_ig, out_ib);
    } else {
        const KpcnVertWeights vw = p.vert_weights[idx];
        float sum_r = 0.f, sum_g = 0.f, sum_b = 0.f, sum_w = 0.f;
        float cr = 0.f, cg = 0.f, cb = 0.f;
        #pragma unroll
        for (int k = 0; k < kKernelTaps; ++k) {
            const int ny = y + (k - kKernelRadius);
            if (ny < 0 || ny >= p.h) continue;
            const std::size_t ni = static_cast<std::size_t>(ny) * sw + static_cast<std::size_t>(x);
            if (k != kKernelRadius) {
                const acg_svgf::GBufferPixel ngb = p.gbuf[ni];
                if (ngb.is_glass != 0u || ngb.mesh_id != mid) continue;
            }
            const KpcnTmpH th = p.tmp_h[ni];
            if (k == kKernelRadius) { cr = th.r; cg = th.g; cb = th.b; }
            const float wk = fp16_to_float(vw.wv[k]);
            sum_r = fmaf(wk, th.r, sum_r);
            sum_g = fmaf(wk, th.g, sum_g);
            sum_b = fmaf(wk, th.b, sum_b);
            sum_w += wk;
        }
        const bool valid_sum = (sum_w > 1e-8f);
        const float inv_w = valid_sum ? (1.0f / sum_w) : 0.f;
        const float sr = valid_sum ? (sum_r * inv_w) : cr;
        const float sg = valid_sum ? (sum_g * inv_w) : cg;
        const float sb = valid_sum ? (sum_b * inv_w) : cb;

        if (is_kpcn_prev_valid(p, idx, mid)) {
            const float alpha = fp16_to_float(vw.alpha);
            const float one_m_a = 1.0f - alpha;
            const acg_svgf::AtrousColor prev_c = p.prev_kpcn[idx];
            out_ir = fmaf(alpha, sr, one_m_a * prev_c.r);
            out_ig = fmaf(alpha, sg, one_m_a * prev_c.g);
            out_ib = fmaf(alpha, sb, one_m_a * prev_c.b);
        } else {
            out_ir = sr;
            out_ig = sg;
            out_ib = sb;
        }
    }

    if (p.next_kpcn != nullptr) {
        p.next_kpcn[idx] = {out_ir, out_ig, out_ib, acg_svgf_cuda::gpu_luma(out_ir, out_ig, out_ib)};
    }
    if (p.next_mesh_id != nullptr) {
        p.next_mesh_id[idx] = mid;
    }
    if (is_kpcn_active(gb)) {
        const float out_lum = acg_svgf_cuda::gpu_luma(out_ir, out_ig, out_ib);
        if (p.out_irrad32 != nullptr) {
            p.out_irrad32[idx] = {out_ir, out_ig, out_ib, out_lum};
        } else if (p.out_irrad16 != nullptr) {
            acg_svgf_cuda::pack_gpu_color(p.out_irrad16 + idx, out_ir, out_ig, out_ib, out_lum);
        }
    }
    apply_kpcn_remod_pixel(p, idx, gb, out_ir, out_ig, out_ib);
}

#endif // __CUDACC__

// ---- CPU / ACG_CUDA_EMU FP32 reference evaluator ----

inline KpcnParams make_kpcn_params(
    int w, int h,
    const KpcnFrameInputs& in,
    bool has_prev,
    const acg_svgf::AtrousColor* prev_kpcn,
    const std::int16_t* prev_mesh_id,
    acg_svgf::AtrousColor* next_kpcn,
    std::int16_t* next_mesh_id,
    KpcnTmpH* tmp_h = nullptr,
    KpcnVertWeights* vert_weights = nullptr,
    const KpcnDeviceWeights* weights = nullptr) noexcept {
    KpcnParams p{};
    p.irrad32 = in.irrad32;
    p.irrad16 = in.irrad16;
    p.irrad_rgb3 = in.irrad_rgb3;
    p.gbuf = in.gbuf;
    p.hist = in.hist;
    p.var_luma = in.var_luma;
    p.direct_hist = in.direct_hist;
    p.disocclude = in.disocclude;
    p.additive_rgb = in.additive_rgb;
    p.prev_kpcn = prev_kpcn;
    p.prev_mesh_id = prev_mesh_id;
    p.next_kpcn = next_kpcn;
    p.next_mesh_id = next_mesh_id;
    p.tmp_h = tmp_h;
    p.vert_weights = vert_weights;
    p.weights = weights;
    p.out_rgb8 = in.out_rgb8;
    p.out_linear_rgb = in.out_linear_rgb;
    p.out_irrad32 = in.out_irrad32;
    p.out_irrad16 = in.out_irrad16;
    p.w = w;
    p.h = h;
    p.direct_mid_mask = in.direct_mid_mask;
    p.has_prev = has_prev ? 1u : 0u;
    p.direct_timber_top_only = in.direct_timber_top_only;
    p.use_fp16_albedo = in.use_fp16_albedo ? 1u : 0u;
    return p;
}

inline void kpcn_eval_cpu_ref(
    int w, int h,
    const KpcnFrameInputs& in,
    const KpcnWeights& weights,
    bool has_prev,
    const acg_svgf::AtrousColor* prev_kpcn,
    const std::int16_t* prev_mesh_id,
    acg_svgf::AtrousColor* next_kpcn,
    std::int16_t* next_mesh_id = nullptr,
    bool simulate_fp16 = false) {
    if (w <= 0 || h <= 0 || !in.gbuf) return;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    const KpcnParams p = make_kpcn_params(
        w, h, in, has_prev, prev_kpcn, prev_mesh_id, next_kpcn, next_mesh_id);

    auto q16 = [simulate_fp16](float v) noexcept -> float {
        return simulate_fp16 ? fp16_to_float(float_to_fp16_rn(v)) : v;
    };

    // 1. Extract 16-channel input features.
    std::vector<float> feat(n * kInChannels, 0.f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * w + x;
            float* f = feat.data() + idx * kInChannels;
            extract_kpcn_features(p, x, y, f);
            if (simulate_fp16) {
                for (int c = 0; c < kInChannels; ++c) f[c] = q16(f[c]);
            }
        }
    }

    // 2. Layer 1: 3x3 depthwise (16) + 1x1 pointwise (16 -> 32) + ReLU.
    std::vector<float> h1(n * kHidChannels, 0.f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float dw[kInChannels]{};
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = kpcn_clamp_i(y + dy, 0, h - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = kpcn_clamp_i(x + dx, 0, w - 1);
                    const int k = (dy + 1) * 3 + (dx + 1);
                    const float* f = feat.data() + (static_cast<std::size_t>(ny) * w + nx) * kInChannels;
                    for (int c = 0; c < kInChannels; ++c) {
                        dw[c] += f[c] * weights.dw1_w[c * 9 + k];
                    }
                }
            }
            for (int c = 0; c < kInChannels; ++c) dw[c] = q16(dw[c]);
            float* dst = h1.data() + (static_cast<std::size_t>(y) * w + x) * kHidChannels;
            for (int o = 0; o < kHidChannels; ++o) {
                float acc = weights.pw1_b[o];
                for (int c = 0; c < kInChannels; ++c) {
                    acc += dw[c] * q16(weights.pw1_w[o * kInChannels + c]);
                }
                dst[o] = q16(acc > 0.f ? acc : 0.f);
            }
        }
    }

    // 3. Layer 2: 3x3 depthwise (32) + 1x1 pointwise (32 -> 32) + residual skip + ReLU
    //    + Layer 3: 1x1 pointwise (32 -> 16) -> softmax/sigmoid -> 5-tap Horizontal apply.
    std::vector<KpcnTmpH> tmp_h(n, KpcnTmpH{0.f, 0.f, 0.f, 0.f});
    std::vector<float> wv_buf(n * 5, 0.f);
    std::vector<float> alpha_buf(n, 1.f);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * w + x;
            const acg_svgf::GBufferPixel& gb = in.gbuf[idx];
            if (!is_kpcn_active(gb)) continue;

            float dw[kHidChannels]{};
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = kpcn_clamp_i(y + dy, 0, h - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = kpcn_clamp_i(x + dx, 0, w - 1);
                    const int k = (dy + 1) * 3 + (dx + 1);
                    const float* s = h1.data() + (static_cast<std::size_t>(ny) * w + nx) * kHidChannels;
                    for (int c = 0; c < kHidChannels; ++c) {
                        dw[c] += s[c] * weights.dw2_w[c * 9 + k];
                    }
                }
            }
            for (int c = 0; c < kHidChannels; ++c) dw[c] = q16(dw[c]);

            const float* skip = h1.data() + idx * kHidChannels;
            float h2[kHidChannels]{};
            for (int o = 0; o < kHidChannels; ++o) {
                float acc = weights.pw2_b[o] + skip[o];
                for (int c = 0; c < kHidChannels; ++c) {
                    acc += dw[c] * q16(weights.pw2_w[o * kHidChannels + c]);
                }
                h2[o] = q16(acc > 0.f ? acc : 0.f);
            }

            float logits[11]{};
            for (int o = 0; o < 11; ++o) {
                float acc = weights.pw3_b[o];
                for (int c = 0; c < kHidChannels; ++c) {
                    acc += h2[c] * q16(weights.pw3_w[o * kHidChannels + c]);
                }
                logits[o] = acc;
            }

            float wh[5], wv[5], alpha = 1.f;
            compute_kpcn_heads(logits, wh, wv, alpha);
            for (int k = 0; k < 5; ++k) wv_buf[idx * 5 + k] = q16(wv[k]);
            alpha_buf[idx] = q16(alpha);

            const std::int16_t mid = gb.mesh_id;
            float sum_r = 0.f, sum_g = 0.f, sum_b = 0.f, sum_w = 0.f;
            float cr = 0.f, cg = 0.f, cb = 0.f;
            for (int k = 0; k < 5; ++k) {
                const int nx = x + (k - 2);
                if (nx < 0 || nx >= w) continue;
                const std::size_t ni = static_cast<std::size_t>(y) * w + nx;
                if (k != 2) {
                    const acg_svgf::GBufferPixel& ngb = in.gbuf[ni];
                    if (ngb.is_glass != 0u || ngb.mesh_id != mid) continue;
                }
                float nr = 0.f, ng = 0.f, nb = 0.f;
                load_irrad_rgb(p, ni, nr, ng, nb);
                if (k == 2) { cr = nr; cg = ng; cb = nb; }
                sum_r += wh[k] * nr;
                sum_g += wh[k] * ng;
                sum_b += wh[k] * nb;
                sum_w += wh[k];
            }
            const bool valid_sum = (sum_w > 1e-8f);
            const float inv_w = valid_sum ? (1.0f / sum_w) : 0.f;
            tmp_h[idx] = {
                valid_sum ? (sum_r * inv_w) : cr,
                valid_sum ? (sum_g * inv_w) : cg,
                valid_sum ? (sum_b * inv_w) : cb,
                0.f
            };
        }
    }

    // 4. Pass V: 5-tap Vertical apply + temporal blend + bypass + remodulation/tonemap.
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * w + x;
            const acg_svgf::GBufferPixel& gb = in.gbuf[idx];
            const std::int16_t mid = gb.mesh_id;
            float out_ir = 0.f, out_ig = 0.f, out_ib = 0.f;
            if (!is_kpcn_active(gb)) {
                load_irrad_rgb(p, idx, out_ir, out_ig, out_ib);
            } else {
                float sum_r = 0.f, sum_g = 0.f, sum_b = 0.f, sum_w = 0.f;
                float cr = 0.f, cg = 0.f, cb = 0.f;
                for (int k = 0; k < 5; ++k) {
                    const int ny = y + (k - 2);
                    if (ny < 0 || ny >= h) continue;
                    const std::size_t ni = static_cast<std::size_t>(ny) * w + x;
                    if (k != 2) {
                        const acg_svgf::GBufferPixel& ngb = in.gbuf[ni];
                        if (ngb.is_glass != 0u || ngb.mesh_id != mid) continue;
                    }
                    const KpcnTmpH& th = tmp_h[ni];
                    if (k == 2) { cr = th.r; cg = th.g; cb = th.b; }
                    const float wk = wv_buf[idx * 5 + k];
                    sum_r += wk * th.r;
                    sum_g += wk * th.g;
                    sum_b += wk * th.b;
                    sum_w += wk;
                }
                const bool valid_sum = (sum_w > 1e-8f);
                const float inv_w = valid_sum ? (1.0f / sum_w) : 0.f;
                const float sr = valid_sum ? (sum_r * inv_w) : cr;
                const float sg = valid_sum ? (sum_g * inv_w) : cg;
                const float sb = valid_sum ? (sum_b * inv_w) : cb;

                if (is_kpcn_prev_valid(p, idx, mid)) {
                    const float alpha = alpha_buf[idx];
                    const float one_m_a = 1.0f - alpha;
                    const acg_svgf::AtrousColor& pc = prev_kpcn[idx];
                    out_ir = alpha * sr + one_m_a * pc.r;
                    out_ig = alpha * sg + one_m_a * pc.g;
                    out_ib = alpha * sb + one_m_a * pc.b;
                } else {
                    out_ir = sr;
                    out_ig = sg;
                    out_ib = sb;
                }
            }
            if (next_kpcn != nullptr) {
                next_kpcn[idx] = {out_ir, out_ig, out_ib, acg_svgf_cuda::gpu_luma(out_ir, out_ig, out_ib)};
            }
            if (next_mesh_id != nullptr) {
                next_mesh_id[idx] = mid;
            }
            if (is_kpcn_active(gb)) {
                const float out_lum = acg_svgf_cuda::gpu_luma(out_ir, out_ig, out_ib);
                if (p.out_irrad32 != nullptr) {
                    p.out_irrad32[idx] = {out_ir, out_ig, out_ib, out_lum};
                } else if (p.out_irrad16 != nullptr) {
                    acg_svgf_cuda::pack_gpu_color(p.out_irrad16 + idx, out_ir, out_ig, out_ib, out_lum);
                }
            }
            apply_kpcn_remod_pixel(p, idx, gb, out_ir, out_ig, out_ib);
        }
    }
}

// Host-side exact CTA tile + XOR SMEM swizzle + 32-lane mma.m16n8k16 emulator
// mirroring kpcn_sm90_predict_apply_h_kernel + kpcn_sm90_apply_v_remod_kernel instruction-for-instruction.
inline void kpcn_eval_tile_mma_emu(
    int w, int h,
    const KpcnFrameInputs& in,
    const KpcnWeights& weights,
    bool has_prev,
    const acg_svgf::AtrousColor* prev_kpcn,
    const std::int16_t* prev_mesh_id,
    acg_svgf::AtrousColor* next_kpcn,
    std::int16_t* next_mesh_id = nullptr) {
    if (w <= 0 || h <= 0 || !in.gbuf) return;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    const KpcnDeviceWeights dw = weights.to_device_weights();
    std::vector<KpcnTmpH> tmp_h(n, KpcnTmpH{0.f, 0.f, 0.f, 0.f});
    std::vector<KpcnVertWeights> vert_w(n, KpcnVertWeights{});
    const KpcnParams p = make_kpcn_params(
        w, h, in, has_prev, prev_kpcn, prev_mesh_id, next_kpcn, next_mesh_id,
        tmp_h.data(), vert_w.data(), &dw);

    const int gx_tiles = (w + kTileW - 1) / kTileW;
    const int gy_tiles = (h + kTileH - 1) / kTileH;

    for (int by = 0; by < gy_tiles; ++by) {
        for (int bx = 0; bx < gx_tiles; ++bx) {
            const int tile_x0 = bx * kTileW;
            const int tile_y0 = by * kTileH;
            bool any_active = false;
            for (int ly = 0; ly < kTileH && !any_active; ++ly) {
                for (int lx = 0; lx < kTileW; ++lx) {
                    const int ox = tile_x0 + lx, oy = tile_y0 + ly;
                    if (ox < w && oy < h && is_kpcn_active(in.gbuf[static_cast<std::size_t>(oy) * w + ox])) {
                        any_active = true;
                        break;
                    }
                }
            }
            if (!any_active) continue;

            std::uint32_t s_in[kInPx][8]{};
            std::uint32_t s_dw1[kL1Pad][8]{};
            std::uint32_t s_h1[kL1Pad][16]{};
            std::uint32_t s_dw2[kOutPx][16]{};
            float s_logits[kOutPx][12]{};

            // Phase 1
            for (int idx = 0; idx < kInPx; ++idx) {
                const int iy = idx / kInW;
                const int ix = idx - iy * kInW;
                const int gx = kpcn_clamp_i(tile_x0 + ix - 2, 0, w - 1);
                const int gy = kpcn_clamp_i(tile_y0 + iy - 2, 0, h - 1);
                float feat[kInChannels];
                extract_kpcn_features(p, gx, gy, feat);
                for (int cp = 0; cp < 8; ++cp) {
                    s_in[idx][cp] = pack_f32x2_to_h2_bits(feat[2 * cp], feat[2 * cp + 1]);
                }
            }
            // Phase 2A
            for (int idx = 0; idx < kL1Px; ++idx) {
                const int l1_y = idx / kL1W;
                const int l1_x = idx - l1_y * kL1W;
                const int raw_gx = tile_x0 + l1_x - 1;
                const int raw_gy = tile_y0 + l1_y - 1;
                const int cx = l1_x + (kpcn_clamp_i(raw_gx, 0, w - 1) - raw_gx) + 1;
                const int cy = l1_y + (kpcn_clamp_i(raw_gy, 0, h - 1) - raw_gy) + 1;
                for (int cp = 0; cp < 8; ++cp) {
                    float acc0 = 0.f, acc1 = 0.f;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int k = (dy + 1) * 3 + (dx + 1);
                            float f0, f1;
                            unpack_h2_to_f32x2(s_in[(cy + dy) * kInW + (cx + dx)][cp], f0, f1);
                            acc0 += f0 * dw.dw1_w[(2 * cp) * 9 + k];
                            acc1 += f1 * dw.dw1_w[(2 * cp + 1) * 9 + k];
                        }
                    }
                    s_dw1[idx][swiz16(idx, cp)] = pack_f32x2_to_h2_bits(acc0, acc1);
                }
            }
            // Phase 2B (emulated 32-lane mma.m16n8k16)
            for (int m_tile = 0; m_tile < 12; ++m_tile) {
                const int m_base = m_tile * 16;
                std::uint32_t a[32][4]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, t = lane & 3;
                    const int r0 = m_base + g, r1 = m_base + g + 8;
                    a[lane][0] = s_dw1[r0][swiz16(r0, t)];
                    a[lane][1] = s_dw1[r1][swiz16(r1, t)];
                    a[lane][2] = s_dw1[r0][swiz16(r0, t + 4)];
                    a[lane][3] = s_dw1[r1][swiz16(r1, t + 4)];
                }
                for (int n_blk = 0; n_blk < 4; ++n_blk) {
                    const int n_base = n_blk * 8;
                    std::uint32_t b[32][2]{};
                    float c[32][4]{}, d[32][4]{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2, t = lane & 3;
                        const int w_row = n_base + g;
                        b[lane][0] = dw.pw1_w_h2[w_row * 8 + t];
                        b[lane][1] = dw.pw1_w_h2[w_row * 8 + t + 4];
                        c[lane][0] = c[lane][2] = dw.pw1_b[n_base + 2 * t];
                        c[lane][1] = c[lane][3] = dw.pw1_b[n_base + 2 * t + 1];
                    }
                    mma_m16n8k16_f16_f32_warp_emu(d, a, b, c);
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2, t = lane & 3;
                        const int r0 = m_base + g, r1 = m_base + g + 8;
                        const int col_h2 = n_blk * 4 + t;
                        s_h1[r0][swiz32(r0, col_h2)] = pack_f32x2_to_h2_bits(
                            d[lane][0] > 0.f ? d[lane][0] : 0.f,
                            d[lane][1] > 0.f ? d[lane][1] : 0.f);
                        s_h1[r1][swiz32(r1, col_h2)] = pack_f32x2_to_h2_bits(
                            d[lane][2] > 0.f ? d[lane][2] : 0.f,
                            d[lane][3] > 0.f ? d[lane][3] : 0.f);
                    }
                }
            }
            // Phase 3
            for (int tid = 0; tid < kOutPx; ++tid) {
                const int cx = (tid & 15) + 1;
                const int cy = (tid >> 4) + 1;
                for (int cp = 0; cp < 16; ++cp) {
                    float acc0 = 0.f, acc1 = 0.f;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int k = (dy + 1) * 3 + (dx + 1);
                            const int h1_row = (cy + dy) * kL1W + (cx + dx);
                            float f0, f1;
                            unpack_h2_to_f32x2(s_h1[h1_row][swiz32(h1_row, cp)], f0, f1);
                            acc0 += f0 * dw.dw2_w[(2 * cp) * 9 + k];
                            acc1 += f1 * dw.dw2_w[(2 * cp + 1) * 9 + k];
                        }
                    }
                    s_dw2[tid][swiz32(tid, cp)] = pack_f32x2_to_h2_bits(acc0, acc1);
                }
            }
            // Phase 4 (register-chained Layer 2 PW + Layer 3 PW via 32-lane mma)
            for (int m_tile = 0; m_tile < 8; ++m_tile) {
                const int m_base = m_tile * 16;
                std::uint32_t a2_0[32][4]{}, a2_1[32][4]{};
                float z0[32][4]{}, z1[32][4]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, t = lane & 3;
                    const int r0 = m_base + g, r1 = m_base + g + 8;
                    a2_0[lane][0] = s_dw2[r0][swiz32(r0, t)];
                    a2_0[lane][1] = s_dw2[r1][swiz32(r1, t)];
                    a2_0[lane][2] = s_dw2[r0][swiz32(r0, t + 4)];
                    a2_0[lane][3] = s_dw2[r1][swiz32(r1, t + 4)];
                    a2_1[lane][0] = s_dw2[r0][swiz32(r0, t + 8)];
                    a2_1[lane][1] = s_dw2[r1][swiz32(r1, t + 8)];
                    a2_1[lane][2] = s_dw2[r0][swiz32(r0, t + 12)];
                    a2_1[lane][3] = s_dw2[r1][swiz32(r1, t + 12)];
                    z0[lane][0] = z0[lane][2] = dw.pw3_b[2 * t];
                    z0[lane][1] = z0[lane][3] = dw.pw3_b[2 * t + 1];
                    z1[lane][0] = z1[lane][2] = dw.pw3_b[8 + 2 * t];
                    z1[lane][1] = z1[lane][3] = dw.pw3_b[8 + 2 * t + 1];
                }
                for (int k3_blk = 0; k3_blk < 2; ++k3_blk) {
                    std::uint32_t a3[32][4]{};
                    for (int sub = 0; sub < 2; ++sub) {
                        const int n_blk = 2 * k3_blk + sub;
                        const int n_base = n_blk * 8;
                        float d[32][4]{};
                        std::uint32_t b0[32][2]{}, b1[32][2]{};
                        for (int lane = 0; lane < 32; ++lane) {
                            const int g = lane >> 2, t = lane & 3;
                            const int r0 = m_base + g, r1 = m_base + g + 8;
                            const int h1_r0 = ((r0 >> 4) + 1) * kL1W + ((r0 & 15) + 1);
                            const int h1_r1 = ((r1 >> 4) + 1) * kL1W + ((r1 & 15) + 1);
                            float s0_lo, s0_hi, s1_lo, s1_hi;
                            unpack_h2_to_f32x2(s_h1[h1_r0][swiz32(h1_r0, n_blk * 4 + t)], s0_lo, s0_hi);
                            unpack_h2_to_f32x2(s_h1[h1_r1][swiz32(h1_r1, n_blk * 4 + t)], s1_lo, s1_hi);
                            d[lane][0] = dw.pw2_b[n_base + 2 * t] + s0_lo;
                            d[lane][1] = dw.pw2_b[n_base + 2 * t + 1] + s0_hi;
                            d[lane][2] = dw.pw2_b[n_base + 2 * t] + s1_lo;
                            d[lane][3] = dw.pw2_b[n_base + 2 * t + 1] + s1_hi;
                            const int w_row = n_base + g;
                            b0[lane][0] = dw.pw2_w_h2[w_row * 16 + t];
                            b0[lane][1] = dw.pw2_w_h2[w_row * 16 + t + 4];
                            b1[lane][0] = dw.pw2_w_h2[w_row * 16 + 8 + t];
                            b1[lane][1] = dw.pw2_w_h2[w_row * 16 + 12 + t];
                        }
                        mma_m16n8k16_f16_f32_warp_emu(d, a2_0, b0, d);
                        mma_m16n8k16_f16_f32_warp_emu(d, a2_1, b1, d);
                        for (int lane = 0; lane < 32; ++lane) {
                            a3[lane][2 * sub] = pack_f32x2_to_h2_bits(
                                d[lane][0] > 0.f ? d[lane][0] : 0.f,
                                d[lane][1] > 0.f ? d[lane][1] : 0.f);
                            a3[lane][2 * sub + 1] = pack_f32x2_to_h2_bits(
                                d[lane][2] > 0.f ? d[lane][2] : 0.f,
                                d[lane][3] > 0.f ? d[lane][3] : 0.f);
                        }
                    }
                    std::uint32_t b3_0[32][2]{}, b3_1[32][2]{};
                    const int k3_h2 = k3_blk * 8;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2, t = lane & 3;
                        b3_0[lane][0] = dw.pw3_w_h2[g * 16 + k3_h2 + t];
                        b3_0[lane][1] = dw.pw3_w_h2[g * 16 + k3_h2 + t + 4];
                        b3_1[lane][0] = dw.pw3_w_h2[(8 + g) * 16 + k3_h2 + t];
                        b3_1[lane][1] = dw.pw3_w_h2[(8 + g) * 16 + k3_h2 + t + 4];
                    }
                    mma_m16n8k16_f16_f32_warp_emu(z0, a3, b3_0, z0);
                    mma_m16n8k16_f16_f32_warp_emu(z1, a3, b3_1, z1);
                }
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, t = lane & 3;
                    const int r0 = m_base + g, r1 = m_base + g + 8;
                    s_logits[r0][2 * t]     = z0[lane][0];
                    s_logits[r0][2 * t + 1] = z0[lane][1];
                    s_logits[r1][2 * t]     = z0[lane][2];
                    s_logits[r1][2 * t + 1] = z0[lane][3];
                    if (t == 0) {
                        s_logits[r0][8] = z1[lane][0];
                        s_logits[r0][9] = z1[lane][1];
                        s_logits[r1][8] = z1[lane][2];
                        s_logits[r1][9] = z1[lane][3];
                    } else if (t == 1) {
                        s_logits[r0][10] = z1[lane][0];
                        s_logits[r1][10] = z1[lane][2];
                    }
                }
            }
            // Phase 5
            for (int tid = 0; tid < kOutPx; ++tid) {
                const int ox = tile_x0 + (tid & 15);
                const int oy = tile_y0 + (tid >> 4);
                if (ox >= w || oy >= h) continue;
                const std::size_t out_idx = static_cast<std::size_t>(oy) * w + ox;
                const acg_svgf::GBufferPixel& gb = in.gbuf[out_idx];
                if (!is_kpcn_active(gb)) continue;
                float wh[5], wv[5], alpha = 1.f;
                compute_kpcn_heads(s_logits[tid], wh, wv, alpha);
                float sum_r = 0.f, sum_g = 0.f, sum_b = 0.f, sum_w = 0.f;
                float cr = 0.f, cg = 0.f, cb = 0.f;
                for (int k = 0; k < 5; ++k) {
                    const int nx = ox + (k - 2);
                    if (nx < 0 || nx >= w) continue;
                    const std::size_t ni = static_cast<std::size_t>(oy) * w + nx;
                    if (k != 2 && (in.gbuf[ni].is_glass != 0u || in.gbuf[ni].mesh_id != gb.mesh_id)) continue;
                    float nr = 0.f, ng = 0.f, nb = 0.f;
                    load_irrad_rgb(p, ni, nr, ng, nb);
                    if (k == 2) { cr = nr; cg = ng; cb = nb; }
                    sum_r += wh[k] * nr;
                    sum_g += wh[k] * ng;
                    sum_b += wh[k] * nb;
                    sum_w += wh[k];
                }
                const bool valid_sum = (sum_w > 1e-8f);
                const float inv_w = valid_sum ? (1.0f / sum_w) : 0.f;
                tmp_h[out_idx] = {
                    valid_sum ? (sum_r * inv_w) : cr,
                    valid_sum ? (sum_g * inv_w) : cg,
                    valid_sum ? (sum_b * inv_w) : cb,
                    0.f
                };
                KpcnVertWeights vw{};
                for (int k = 0; k < 5; ++k) vw.wv[k] = float_to_fp16_rn(wv[k]);
                vw.alpha = float_to_fp16_rn(alpha);
                vert_w[out_idx] = vw;
            }
        }
    }

    // Kernel 2 emulation
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * w + x;
            const acg_svgf::GBufferPixel& gb = in.gbuf[idx];
            const std::int16_t mid = gb.mesh_id;
            float out_ir = 0.f, out_ig = 0.f, out_ib = 0.f;
            if (!is_kpcn_active(gb)) {
                load_irrad_rgb(p, idx, out_ir, out_ig, out_ib);
            } else {
                const KpcnVertWeights& vw = vert_w[idx];
                float sum_r = 0.f, sum_g = 0.f, sum_b = 0.f, sum_w = 0.f;
                float cr = 0.f, cg = 0.f, cb = 0.f;
                for (int k = 0; k < 5; ++k) {
                    const int ny = y + (k - 2);
                    if (ny < 0 || ny >= h) continue;
                    const std::size_t ni = static_cast<std::size_t>(ny) * w + x;
                    if (k != 2 && (in.gbuf[ni].is_glass != 0u || in.gbuf[ni].mesh_id != mid)) continue;
                    const KpcnTmpH& th = tmp_h[ni];
                    if (k == 2) { cr = th.r; cg = th.g; cb = th.b; }
                    const float wk = fp16_to_float(vw.wv[k]);
                    sum_r += wk * th.r;
                    sum_g += wk * th.g;
                    sum_b += wk * th.b;
                    sum_w += wk;
                }
                const bool valid_sum = (sum_w > 1e-8f);
                const float inv_w = valid_sum ? (1.0f / sum_w) : 0.f;
                const float sr = valid_sum ? (sum_r * inv_w) : cr;
                const float sg = valid_sum ? (sum_g * inv_w) : cg;
                const float sb = valid_sum ? (sum_b * inv_w) : cb;
                if (is_kpcn_prev_valid(p, idx, mid)) {
                    const float alpha = fp16_to_float(vw.alpha);
                    const float one_m_a = 1.0f - alpha;
                    const acg_svgf::AtrousColor& pc = prev_kpcn[idx];
                    out_ir = alpha * sr + one_m_a * pc.r;
                    out_ig = alpha * sg + one_m_a * pc.g;
                    out_ib = alpha * sb + one_m_a * pc.b;
                } else {
                    out_ir = sr;
                    out_ig = sg;
                    out_ib = sb;
                }
            }
            if (next_kpcn != nullptr) {
                next_kpcn[idx] = {out_ir, out_ig, out_ib, acg_svgf_cuda::gpu_luma(out_ir, out_ig, out_ib)};
            }
            if (next_mesh_id != nullptr) {
                next_mesh_id[idx] = mid;
            }
            if (is_kpcn_active(gb)) {
                const float out_lum = acg_svgf_cuda::gpu_luma(out_ir, out_ig, out_ib);
                if (p.out_irrad32 != nullptr) {
                    p.out_irrad32[idx] = {out_ir, out_ig, out_ib, out_lum};
                } else if (p.out_irrad16 != nullptr) {
                    acg_svgf_cuda::pack_gpu_color(p.out_irrad16 + idx, out_ir, out_ig, out_ib, out_lum);
                }
            }
            apply_kpcn_remod_pixel(p, idx, gb, out_ir, out_ig, out_ib);
        }
    }
}

// ============================================================================
// KPCN2: Pre-SVGF Hopper sm_90 Tensor Core 3-Scale Non-Separable Neural-Bilateral
// ============================================================================
//
// Replaces SVGF's 3-level fixed a-trous inside CudaSvgfState::process_custom(spatial_fn):
//   - Binary format "KPCN2\0\0\0" (40-byte header + FNV-1a checksum):
//       C_in=16, C_hid=32, C_out=32, k_spatial=3, flags=n_scales=3 (step=1,2,4).
//   - Input Features (C_in=16):
//       [log1p(irrad_rgb), log1p(var_luma), log1p(direct_rgb), clamp(hist_len/64,0,1),
//        nx, ny, nz, depth/(1+depth), clamp(20*grad_z,0,1), wake_flag, alb_luma, static_safe_f]
//   - Encoder (cuda_kpcn2_pred_kernel, __launch_bounds__(128, 4), 26.0 KB SMEM):
//       16 -> 32 -> 32 -> 32 depthwise-separable ResNet via mma.sync.aligned.m16n8k16.
//       Emits 32 int8 logits/pixel (fixed scale 1/16, range [-8.0, +7.9375]):
//         scale s in {0,1,2}: ch 10*s+0..8 = 3x3 spatial logits a_{s,k}, ch 10*s+9 = beta_{l,s}
//         ch 30 = beta_n (scaled by 32*softplus), ch 31 = beta_z (scaled by 2*softplus).
//   - Apply (cuda_kpcn2_apply_kernel<UseFp16, Step, WriteHist, FuseRemod>, __launch_bounds__(128, 4)):
//       Online flash-softmax bilateral filter (0 local arrays, 0 spill) with hard same-mesh_id
//       & non-glass mask, variance propagation sum_k(w_k^2 * var_k), step=1 !eff_static_safe
//       next_hist writeback, and step=4 fused SVGF remodulation + exact glass/ball micro-filter
//       and emissive (29/30/31) / miss (<0) / ball (>=100) bypass.

struct alignas(16) Kpcn2Logits {
    std::int8_t v[kV2OutChannels];
};
static_assert(sizeof(Kpcn2Logits) == 32 && std::is_trivially_copyable_v<Kpcn2Logits>,
              "Kpcn2Logits must be 32-byte trivially copyable");

// Per-scale coalesced SoA logit layout: 9 uint32_t planes (3 planes/scale, 36 B/px total).
// Each KPCN2 apply pass (Step=1,2,4) reads strictly its 3 contiguous planes (12 B/px, -62.5% BW):
//   Plane s*3+0: q[10*s + 0..3]
//   Plane s*3+1: q[10*s + 4..7]
//   Plane s*3+2: q[10*s + 8], q[10*s + 9] (beta_l), q[30] (beta_n), q[31] (beta_z)
inline constexpr int kV2LogitPlanesPerScale = 3;
inline constexpr int kV2LogitSoaPlanes      = kV2NumScales * kV2LogitPlanesPerScale; // 9

ACG_HD ACG_ALWAYS_INLINE std::uint32_t pack_i8x4(
    std::int8_t b0, std::int8_t b1, std::int8_t b2, std::int8_t b3) noexcept {
    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(b0)) |
           (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b1)) << 8) |
           (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b2)) << 16) |
           (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b3)) << 24);
}

ACG_HD ACG_ALWAYS_INLINE std::int8_t unpack_i8_lane(std::uint32_t w, int lane) noexcept {
    const std::uint8_t u = static_cast<std::uint8_t>((w >> (lane * 8)) & 0xffu);
    std::int8_t s = 0;
    std::memcpy(&s, &u, sizeof(s));
    return s;
}

ACG_HD ACG_ALWAYS_INLINE std::int8_t extract_kpcn2_spatial_q(
    std::uint32_t w0, std::uint32_t w1, std::uint32_t w2, int k) noexcept {
    const std::uint32_t word = (k < 4) ? w0 : ((k < 8) ? w1 : w2);
    return unpack_i8_lane(word, k & 3);
}

ACG_HD ACG_ALWAYS_INLINE void store_kpcn2_logits_soa_pixel(
    std::uint32_t* logits_soa, std::size_t np, std::size_t idx,
    const std::int8_t q[kV2OutChannels]) noexcept {
    const std::int8_t q30 = q[30];
    const std::int8_t q31 = q[31];
    std::uint32_t* dst = logits_soa + idx;
    #pragma unroll
    for (int s = 0; s < kV2NumScales; ++s) {
        const int b = s * 10;
        *dst = pack_i8x4(q[b + 0], q[b + 1], q[b + 2], q[b + 3]); dst += np;
        *dst = pack_i8x4(q[b + 4], q[b + 5], q[b + 6], q[b + 7]); dst += np;
        *dst = pack_i8x4(q[b + 8], q[b + 9], q30, q31);
        if (s + 1 < kV2NumScales) dst += np;
    }
}

inline void unpack_kpcn2_logits_soa_pixel(
    const std::uint32_t* logits_soa, std::size_t np, std::size_t idx,
    Kpcn2Logits& out) noexcept {
    for (int s = 0; s < kV2NumScales; ++s) {
        const int b = s * 10;
        const std::uint32_t w0 = logits_soa[static_cast<std::size_t>(s * 3 + 0) * np + idx];
        const std::uint32_t w1 = logits_soa[static_cast<std::size_t>(s * 3 + 1) * np + idx];
        const std::uint32_t w2 = logits_soa[static_cast<std::size_t>(s * 3 + 2) * np + idx];
        out.v[b + 0] = unpack_i8_lane(w0, 0);
        out.v[b + 1] = unpack_i8_lane(w0, 1);
        out.v[b + 2] = unpack_i8_lane(w0, 2);
        out.v[b + 3] = unpack_i8_lane(w0, 3);
        out.v[b + 4] = unpack_i8_lane(w1, 0);
        out.v[b + 5] = unpack_i8_lane(w1, 1);
        out.v[b + 6] = unpack_i8_lane(w1, 2);
        out.v[b + 7] = unpack_i8_lane(w1, 3);
        out.v[b + 8] = unpack_i8_lane(w2, 0);
        out.v[b + 9] = unpack_i8_lane(w2, 1);
        if (s == 0) {
            out.v[30] = unpack_i8_lane(w2, 2);
            out.v[31] = unpack_i8_lane(w2, 3);
        }
    }
}

struct alignas(16) KpcnV2DeviceWeights {
    float dw1_w[kDw1Count];                         // 576 B:  [16][9]
    float dw2_w[kDw2Count];                         // 1152 B: [32][9]
    std::uint32_t pw1_w_h2[kHidChannels * 8];       // 1024 B: [32][16] FP16 -> [32][8] half2
    std::uint32_t pw2_w_h2[kHidChannels * 16];      // 2048 B: [32][32] FP16 -> [32][16] half2
    std::uint32_t pw3_w_h2[kV2OutChannels * 16];    // 2048 B: [32][32] FP16 -> [32][16] half2
    float pw1_b[kHidChannels];                      // 128 B
    float pw2_b[kHidChannels];                      // 128 B
    float pw3_b[kV2OutChannels];                    // 128 B
};
static_assert(sizeof(KpcnV2DeviceWeights) == 7232 &&
              std::is_trivially_copyable_v<KpcnV2DeviceWeights>,
              "KpcnV2DeviceWeights must be 7232 bytes and trivially copyable");

struct KpcnV2Weights {
    float dw1_w[kDw1Count]{};
    float pw1_w[kPw1Count]{};
    float pw1_b[kHidChannels]{};
    float dw2_w[kDw2Count]{};
    float pw2_w[kPw2Count]{};
    float pw2_b[kHidChannels]{};
    float pw3_w[kV2Pw3Count]{};
    float pw3_b[kV2OutChannels]{};

    KpcnV2DeviceWeights to_device_weights() const noexcept {
        KpcnV2DeviceWeights d{};
        for (int i = 0; i < kDw1Count; ++i) d.dw1_w[i] = dw1_w[i];
        for (int i = 0; i < kDw2Count; ++i) d.dw2_w[i] = dw2_w[i];
        for (int r = 0; r < kHidChannels; ++r) {
            for (int c = 0; c < kInChannels / 2; ++c) {
                d.pw1_w_h2[r * 8 + c] = pack_f32x2_to_h2_bits(
                    pw1_w[r * kInChannels + 2 * c], pw1_w[r * kInChannels + 2 * c + 1]);
            }
            d.pw1_b[r] = pw1_b[r];
        }
        for (int r = 0; r < kHidChannels; ++r) {
            for (int c = 0; c < kHidChannels / 2; ++c) {
                d.pw2_w_h2[r * 16 + c] = pack_f32x2_to_h2_bits(
                    pw2_w[r * kHidChannels + 2 * c], pw2_w[r * kHidChannels + 2 * c + 1]);
            }
            d.pw2_b[r] = pw2_b[r];
        }
        for (int r = 0; r < kV2OutChannels; ++r) {
            for (int c = 0; c < kHidChannels / 2; ++c) {
                d.pw3_w_h2[r * 16 + c] = pack_f32x2_to_h2_bits(
                    pw3_w[r * kHidChannels + 2 * c], pw3_w[r * kHidChannels + 2 * c + 1]);
            }
            d.pw3_b[r] = pw3_b[r];
        }
        return d;
    }
};

// Exact epoch-0 SVGF 3-level 3x3 a-trous initializer:
//   - a_{s,k} = log([1/16, 2/16, 1/16, 2/16, 4/16, 2/16, 1/16, 2/16, 1/16])
//   - beta_{l,s} = softplus_inv(0.25)        -> softplus ~= 0.25 (sigma_l = 4*sqrt(var))
//   - beta_n     = softplus_inv(128 / 32)    -> 32*softplus ~= 128 (ndot^128, zero int8 clipping)
//   - beta_z     = softplus_inv(1 / 2)       -> 2*softplus  ~= 1.0 (|dz| / (grad_z*step + 1e-4))
inline void init_kpcn2_svgf_default_weights(KpcnV2Weights& w) noexcept {
    w = KpcnV2Weights{};
    for (int c = 0; c < kInChannels; ++c) w.dw1_w[c * 9 + 4] = 1.0f;
    const float k3x3[9] = {
        1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f,
        2.0f / 16.0f, 4.0f / 16.0f, 2.0f / 16.0f,
        1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f
    };
    const float bl_init = kpcn_softplus_inv(0.25f);
    for (int s = 0; s < kV2NumScales; ++s) {
        const int base = s * 10;
        for (int k = 0; k < 9; ++k) {
            w.pw3_b[base + k] = logf(k3x3[k]);
        }
        w.pw3_b[base + 9] = bl_init;
    }
    w.pw3_b[30] = kpcn_softplus_inv(128.0f / kV2BetaNScale);
    w.pw3_b[31] = kpcn_softplus_inv(1.0f / kV2BetaZScale);
}

// Built-in Wave-20 trained 6.4 KB FP16 KPCN2 default weights (bit-exact from kpcn2_trained_weights.h;
// trained strictly on disjoint break seeds s101..s103, val s104; generalizes out-of-sample on s42 & s77).
inline void init_kpcn2_trained_default_weights(KpcnV2Weights& w) noexcept {
    w = KpcnV2Weights{};
    for (int i = 0; i < kDw1Count; ++i) w.dw1_w[i] = fp16_to_float(trained_v2::kDw1W[i]);
    for (int i = 0; i < kPw1Count; ++i) w.pw1_w[i] = fp16_to_float(trained_v2::kPw1W[i]);
    for (int i = 0; i < kHidChannels; ++i) w.pw1_b[i] = trained_v2::kPw1B[i];
    for (int i = 0; i < kDw2Count; ++i) w.dw2_w[i] = fp16_to_float(trained_v2::kDw2W[i]);
    for (int i = 0; i < kPw2Count; ++i) w.pw2_w[i] = fp16_to_float(trained_v2::kPw2W[i]);
    for (int i = 0; i < kHidChannels; ++i) w.pw2_b[i] = trained_v2::kPw2B[i];
    for (int i = 0; i < kV2Pw3Count; ++i) w.pw3_w[i] = fp16_to_float(trained_v2::kPw3W[i]);
    for (int i = 0; i < kV2OutChannels; ++i) w.pw3_b[i] = trained_v2::kPw3B[i];
}

inline bool save_v2_weights_file(const char* path, const KpcnV2Weights& w,
                                 bool as_fp16 = true, std::string* err = nullptr) {
    if (!path || !*path) {
        if (err) *err = "KPCN2 weight path is empty";
        return false;
    }
    const std::size_t weight_elems = static_cast<std::size_t>(
        kDw1Count + kPw1Count + kDw2Count + kPw2Count + kV2Pw3Count);
    const std::size_t bias_elems = static_cast<std::size_t>(
        kHidChannels + kHidChannels + kV2OutChannels);
    const std::size_t payload_bytes =
        weight_elems * (as_fp16 ? sizeof(std::uint16_t) : sizeof(float)) +
        bias_elems * sizeof(float);

    std::vector<std::uint8_t> payload;
    payload.reserve(payload_bytes);

    auto append_weights = [&](const float* src, int count) {
        if (as_fp16) {
            for (int i = 0; i < count; ++i) {
                const std::uint16_t h = float_to_fp16_rn(src[i]);
                payload.push_back(static_cast<std::uint8_t>(h & 0xffu));
                payload.push_back(static_cast<std::uint8_t>(h >> 8));
            }
        } else {
            const auto* p = reinterpret_cast<const std::uint8_t*>(src);
            payload.insert(payload.end(), p, p + static_cast<std::size_t>(count) * sizeof(float));
        }
    };
    auto append_f32 = [&](const float* src, int count) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(src);
        payload.insert(payload.end(), p, p + static_cast<std::size_t>(count) * sizeof(float));
    };

    append_weights(w.dw1_w, kDw1Count);
    append_weights(w.pw1_w, kPw1Count);
    append_f32(w.pw1_b, kHidChannels);
    append_weights(w.dw2_w, kDw2Count);
    append_weights(w.pw2_w, kPw2Count);
    append_f32(w.pw2_b, kHidChannels);
    append_weights(w.pw3_w, kV2Pw3Count);
    append_f32(w.pw3_b, kV2OutChannels);

    KpcnBinaryHeader hdr{};
    const char magic[8] = {'K', 'P', 'C', 'N', '2', '\0', '\0', '\0'};
    std::memcpy(hdr.magic, magic, 8);
    hdr.version   = kV2FormatVersion;
    hdr.dtype     = as_fp16 ? kDtypeFp16 : kDtypeFp32;
    hdr.c_in      = static_cast<std::uint32_t>(kInChannels);
    hdr.c_hid     = static_cast<std::uint32_t>(kHidChannels);
    hdr.c_out     = static_cast<std::uint32_t>(kV2OutChannels);
    hdr.k_spatial = static_cast<std::uint32_t>(kV2KernelSpatial);
    hdr.flags     = static_cast<std::uint32_t>(kV2NumScales);
    hdr.checksum  = fnv1a_32(payload.data(), payload.size());

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = std::string("failed to open KPCN2 weights for writing: ") + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
    if (!ofs.good()) {
        if (err) *err = std::string("failed writing KPCN2 weights: ") + path;
        return false;
    }
    return true;
}

inline bool load_v2_weights_file(const char* path, KpcnV2Weights& out, std::string* err = nullptr) {
    if (!path || !*path) {
        if (err) *err = "KPCN2 weight path is empty";
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = std::string("failed to open KPCN2 weights: ") + path;
        return false;
    }
    KpcnBinaryHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs.good()) {
        if (err) *err = std::string("truncated KPCN2 header: ") + path;
        return false;
    }
    const char expected_magic[8] = {'K', 'P', 'C', 'N', '2', '\0', '\0', '\0'};
    if (std::memcmp(hdr.magic, expected_magic, 8) != 0) {
        if (err) *err = std::string("invalid KPCN2 magic (expected KPCN2): ") + path;
        return false;
    }
    if (hdr.version != kV2FormatVersion) {
        if (err) *err = "unsupported KPCN2 weights version: " + std::to_string(hdr.version);
        return false;
    }
    if (hdr.dtype != kDtypeFp32 && hdr.dtype != kDtypeFp16) {
        if (err) *err = "unsupported KPCN2 weights dtype: " + std::to_string(hdr.dtype);
        return false;
    }
    if (hdr.c_in != static_cast<std::uint32_t>(kInChannels) ||
        hdr.c_hid != static_cast<std::uint32_t>(kHidChannels) ||
        hdr.c_out != static_cast<std::uint32_t>(kV2OutChannels) ||
        hdr.k_spatial != static_cast<std::uint32_t>(kV2KernelSpatial) ||
        (hdr.flags != 0u && hdr.flags != static_cast<std::uint32_t>(kV2NumScales))) {
        if (err) *err = "KPCN2 weights shape mismatch (expected 16->32->32->32, k=3, n_scales=3)";
        return false;
    }

    const bool is_fp16 = (hdr.dtype == kDtypeFp16);
    const std::size_t weight_elems = static_cast<std::size_t>(
        kDw1Count + kPw1Count + kDw2Count + kPw2Count + kV2Pw3Count);
    const std::size_t bias_elems = static_cast<std::size_t>(
        kHidChannels + kHidChannels + kV2OutChannels);
    const std::size_t payload_bytes =
        weight_elems * (is_fp16 ? sizeof(std::uint16_t) : sizeof(float)) +
        bias_elems * sizeof(float);

    std::vector<std::uint8_t> payload(payload_bytes);
    ifs.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload_bytes));
    if (!ifs.good()) {
        if (err) *err = std::string("truncated KPCN2 weights payload: ") + path;
        return false;
    }
    if (hdr.checksum != 0u) {
        const std::uint32_t actual = fnv1a_32(payload.data(), payload.size());
        if (actual != hdr.checksum) {
            if (err) *err = std::string("KPCN2 weights checksum mismatch: ") + path;
            return false;
        }
    }

    KpcnV2Weights loaded{};
    std::size_t off = 0;
    auto read_weights = [&](float* dst, int count) {
        if (is_fp16) {
            for (int i = 0; i < count; ++i) {
                const std::uint16_t h = static_cast<std::uint16_t>(
                    static_cast<std::uint16_t>(payload[off]) |
                    (static_cast<std::uint16_t>(payload[off + 1]) << 8));
                dst[i] = fp16_to_float(h);
                off += 2;
            }
        } else {
            const std::size_t nb = static_cast<std::size_t>(count) * sizeof(float);
            std::memcpy(dst, payload.data() + off, nb);
            off += nb;
        }
    };
    auto read_f32 = [&](float* dst, int count) {
        const std::size_t nb = static_cast<std::size_t>(count) * sizeof(float);
        std::memcpy(dst, payload.data() + off, nb);
        off += nb;
    };

    read_weights(loaded.dw1_w, kDw1Count);
    read_weights(loaded.pw1_w, kPw1Count);
    read_f32(loaded.pw1_b, kHidChannels);
    read_weights(loaded.dw2_w, kDw2Count);
    read_weights(loaded.pw2_w, kPw2Count);
    read_f32(loaded.pw2_b, kHidChannels);
    read_weights(loaded.pw3_w, kV2Pw3Count);
    read_f32(loaded.pw3_b, kV2OutChannels);

    auto all_finite = [](const float* a, int n) -> bool {
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(a[i])) return false;
        }
        return true;
    };
    if (!all_finite(loaded.dw1_w, kDw1Count) || !all_finite(loaded.pw1_w, kPw1Count) ||
        !all_finite(loaded.pw1_b, kHidChannels) || !all_finite(loaded.dw2_w, kDw2Count) ||
        !all_finite(loaded.pw2_w, kPw2Count) || !all_finite(loaded.pw2_b, kHidChannels) ||
        !all_finite(loaded.pw3_w, kV2Pw3Count) || !all_finite(loaded.pw3_b, kV2OutChannels)) {
        if (err) *err = std::string("KPCN2 weights contain non-finite NaN/Inf values: ") + path;
        return false;
    }

    out = loaded;
    return true;
}

inline bool load_v2_weights_from_env_or_default(
    KpcnV2Weights& out,
    const char* env_name = "ACG_KPCN_WEIGHTS",
    bool* loaded_from_file = nullptr,
    std::string* err = nullptr) {
    if (loaded_from_file) *loaded_from_file = false;
    const char* env_path = (env_name && *env_name) ? std::getenv(env_name) : nullptr;
    if (env_path && *env_path) {
        if (load_v2_weights_file(env_path, out, err)) {
            if (loaded_from_file) *loaded_from_file = true;
            return true;
        }
        init_kpcn2_trained_default_weights(out);
        return false;
    }
    init_kpcn2_trained_default_weights(out);
    return true;
}

// __grid_constant__ parameter block for KPCN2 Pred & Apply kernels (256 bytes <= 4096 B).
struct alignas(16) Kpcn2Params {
    const void* src_col = nullptr;
    void* dst_col = nullptr;
    const float* src_var = nullptr;
    float* dst_var = nullptr;
    const acg_svgf::GBufferPixel* gbuf = nullptr;
    const acg_svgf::AtrousGeom* geom = nullptr;
    const std::int16_t* mesh_id = nullptr;
    const std::uint8_t* flags = nullptr;
    const float* grad_z = nullptr;
    const std::uint8_t* static_safe = nullptr;
    const std::uint8_t* disocclude = nullptr;
    const std::uint8_t* ring_tag = nullptr;
    acg_svgf::HistoryPixel* next_hist = nullptr;
    const acg_svgf::DirectHist* direct_hist = nullptr;
    const float* additive_rgb = nullptr;
    float* linear_rgb = nullptr;
    unsigned char* out_rgb8 = nullptr;
    Kpcn2Logits* logits = nullptr;
    std::uint32_t* logits_soa = nullptr;
    const KpcnV2DeviceWeights* weights = nullptr;

    int w = 0;
    int h = 0;
    std::uint32_t direct_mid_mask = 1u;
    int glass_temporal = 0;
    int ball_temporal = 0;
    int ball_reproj = 0;
    float ball_micro_scale[16] = {};
    std::uint8_t direct_timber_top_only = 0u;
    std::uint8_t use_ring_no_l0_wb = 0u;
    std::uint8_t guard_flags = 0u;
    std::uint8_t is_s1_canon = 0u;
    std::uint8_t flags_has_ball_adj = 0u;
};
static_assert(std::is_trivially_copyable_v<Kpcn2Params> &&
              sizeof(Kpcn2Params) % 16 == 0 &&
              sizeof(Kpcn2Params) <= 4096,
              "Kpcn2Params must be trivially copyable, 16-byte aligned, and <= 4096 bytes");

inline Kpcn2Params make_kpcn2_params(
    const acg_svgf_cuda::CudaSvgfParams& sp,
    Kpcn2Logits* logits = nullptr,
    const KpcnV2DeviceWeights* weights = nullptr,
    std::uint8_t guard_flags = 0u,
    std::uint8_t is_s1_canon = 0u,
    std::uint32_t* logits_soa = nullptr) noexcept {
    Kpcn2Params p{};
    p.src_col = sp.src_col;
    p.dst_col = sp.dst_col;
    p.src_var = sp.src_var;
    p.dst_var = sp.dst_var;
    p.gbuf = sp.gbuf;
    p.geom = sp.geom;
    p.mesh_id = sp.mesh_id;
    p.flags = sp.flags;
    p.grad_z = sp.grad_z;
    p.static_safe = sp.static_safe;
    p.disocclude = sp.disocclude;
    p.ring_tag = sp.ring_tag;
    p.next_hist = sp.next_hist;
    p.direct_hist = sp.direct_hist;
    p.additive_rgb = sp.additive_rgb;
    p.linear_rgb = sp.linear_rgb;
    p.out_rgb8 = sp.out_rgb8;
    p.logits = logits;
    p.logits_soa = logits_soa;
    p.weights = weights;
    p.w = sp.w;
    p.h = sp.h;
    p.direct_mid_mask = sp.direct_mid_mask;
    p.glass_temporal = sp.glass_temporal;
    p.ball_temporal = sp.ball_temporal;
    p.ball_reproj = sp.ball_reproj;
    for (int b = 0; b < 16; ++b) p.ball_micro_scale[b] = sp.ball_micro_scale[b];
    p.direct_timber_top_only = sp.direct_timber_top_only;
    p.use_ring_no_l0_wb = sp.use_ring_no_l0_wb;
    p.guard_flags = guard_flags;
    p.is_s1_canon = is_s1_canon;
    p.flags_has_ball_adj = sp.flags_has_ball_adj;
    return p;
}

// Compute SVGF-identical 4-neighbor same-mesh_id max |depth - nb.depth| on the fly from gbuf
// (or read precomputed sp.grad_z when available for 0 extra bandwidth).
ACG_HD ACG_ALWAYS_INLINE float compute_kpcn2_grad_z(
    const acg_svgf::GBufferPixel* gbuf, const float* grad_z_buf,
    int w, int h, int gx, int gy,
    std::int16_t mid, float center_depth) noexcept {
    const std::size_t sw = static_cast<std::size_t>(w);
    const std::size_t idx = static_cast<std::size_t>(gy) * sw + static_cast<std::size_t>(gx);
    if (grad_z_buf != nullptr) {
        const float v = grad_z_buf[idx];
        return (kpcn_isfinite(v) && v > 0.f) ? v : 0.f;
    }
    float gz = 0.f;
    if (mid >= 0 && kpcn_isfinite(center_depth)) {
        if (gx + 1 < w) {
            const acg_svgf::GBufferPixel nb = gbuf[idx + 1];
            if (nb.mesh_id == mid && kpcn_isfinite(nb.depth)) {
                const float d = fabsf(nb.depth - center_depth);
                if (d > gz) gz = d;
            }
        }
        if (gx > 0) {
            const acg_svgf::GBufferPixel nb = gbuf[idx - 1];
            if (nb.mesh_id == mid && kpcn_isfinite(nb.depth)) {
                const float d = fabsf(nb.depth - center_depth);
                if (d > gz) gz = d;
            }
        }
        if (gy + 1 < h) {
            const acg_svgf::GBufferPixel nb = gbuf[idx + sw];
            if (nb.mesh_id == mid && kpcn_isfinite(nb.depth)) {
                const float d = fabsf(nb.depth - center_depth);
                if (d > gz) gz = d;
            }
        }
        if (gy > 0) {
            const acg_svgf::GBufferPixel nb = gbuf[idx - sw];
            if (nb.mesh_id == mid && kpcn_isfinite(nb.depth)) {
                const float d = fabsf(nb.depth - center_depth);
                if (d > gz) gz = d;
            }
        }
    }
    return gz;
}

// Extract the exact 16-channel KPCN2 feature vector per pixel (exact mma.m16n8k16 K=16):
//   [0..2]  log1p(irrad_r, irrad_g, irrad_b)
//   [3]     log1p(var_luma)
//   [4..6]  log1p(direct_r, direct_g, direct_b)
//   [7]     clamp(hist_len / 64, 0, 1)
//   [8..10] clamp(nx, ny, nz, -1, 1)
//   [11]    depth / (1 + depth)
//   [12]    clamp(20 * grad_z, 0, 1)
//   [13]    wake_flag
//   [14]    alb_luma
//   [15]    static_safe_f
template<bool UseFp16>
ACG_HD ACG_ALWAYS_INLINE void extract_kpcn2_features(
    const Kpcn2Params& p, int gx, int gy, float feat[kInChannels]) noexcept {
    const std::size_t idx = static_cast<std::size_t>(gy) * static_cast<std::size_t>(p.w) +
                            static_cast<std::size_t>(gx);
    const acg_svgf::GBufferPixel gb = p.gbuf[idx];
    const std::int16_t mid = gb.mesh_id;

    float ir = 0.f, ig = 0.f, ib = 0.f;
    if (p.src_col != nullptr) {
        const auto* col = static_cast<const acg_svgf_cuda::GpuWorkingColor<UseFp16>*>(p.src_col);
        const acg_svgf::AtrousColor c = acg_svgf_cuda::unpack_gpu_color(col[idx]);
        ir = c.r; ig = c.g; ib = c.b;
    }

    float vl = 0.f;
    float hlen = 0.f;
    if (p.next_hist != nullptr) {
        const acg_svgf::HistoryPixel hp = p.next_hist[idx];
        hlen = kpcn_isfinite(hp.history_len) ? kpcn_clamp(hp.history_len, 0.f, 64.f) : 0.f;
        if (p.src_var == nullptr) {
            const float v = hp.m2 - hp.m1 * hp.m1;
            vl = (kpcn_isfinite(v) && v > 0.f) ? v : 0.f;
        }
    }
    if (p.src_var != nullptr) {
        const float v = p.src_var[idx];
        vl = (kpcn_isfinite(v) && v > 0.f) ? v : 0.f;
    }

    float dr = 0.f, dg = 0.f, db = 0.f;
    if (p.direct_hist != nullptr &&
        acg_svgf_cuda::gpu_is_direct_px(mid, gb.ny, p.direct_hist,
                                        p.direct_mid_mask, p.direct_timber_top_only)) {
        const acg_svgf::DirectHist dh = p.direct_hist[idx];
        dr = dh.r; dg = dh.g; db = dh.b;
    }

    const float nx = kpcn_isfinite(gb.nx) ? kpcn_clamp(gb.nx, -1.f, 1.f) : 0.f;
    const float ny = kpcn_isfinite(gb.ny) ? kpcn_clamp(gb.ny, -1.f, 1.f) : 0.f;
    const float nz = kpcn_isfinite(gb.nz) ? kpcn_clamp(gb.nz, -1.f, 1.f) : 0.f;
    const float dep_raw = (kpcn_isfinite(gb.depth) && gb.depth > 0.f)
                              ? kpcn_min(gb.depth, 1000.f) : 0.f;
    const float depth_norm = dep_raw / (1.0f + dep_raw);
    const float gz = compute_kpcn2_grad_z(p.gbuf, p.grad_z, p.w, p.h, gx, gy, mid, gb.depth);
    const float grad_z_feat = kpcn_clamp(20.0f * gz, 0.f, 1.f);

    constexpr std::uint8_t kWakeBits = static_cast<std::uint8_t>(
        acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover | acg_svgf::kDisWakeEdgePen);
    const float wake_flag =
        (p.disocclude != nullptr && (p.disocclude[idx] & kWakeBits) != 0u) ? 1.0f : 0.0f;

    float alb_luma = 1.0f;
    if (gb.demodulate != 0u) {
        const float ar = (kpcn_isfinite(gb.ar) && gb.ar > 0.f) ? gb.ar : 0.f;
        const float ag = (kpcn_isfinite(gb.ag) && gb.ag > 0.f) ? gb.ag : 0.f;
        const float ab = (kpcn_isfinite(gb.ab) && gb.ab > 0.f) ? gb.ab : 0.f;
        alb_luma = kpcn_clamp(acg_svgf_cuda::gpu_luma(ar, ag, ab), 0.f, 1.f);
    }

    const bool eff_static_safe = (p.static_safe != nullptr && p.static_safe[idx] != 0u &&
        (!p.disocclude || (p.disocclude[idx] & (acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover)) == 0u));
    const float static_safe_f = eff_static_safe ? 1.0f : 0.0f;

    feat[0]  = kpcn_log1p_safe(ir);
    feat[1]  = kpcn_log1p_safe(ig);
    feat[2]  = kpcn_log1p_safe(ib);
    feat[3]  = kpcn_log1p_safe(vl);
    feat[4]  = kpcn_log1p_safe(dr);
    feat[5]  = kpcn_log1p_safe(dg);
    feat[6]  = kpcn_log1p_safe(db);
    feat[7]  = hlen * (1.0f / 64.0f);
    feat[8]  = nx;
    feat[9]  = ny;
    feat[10] = nz;
    feat[11] = depth_norm;
    feat[12] = grad_z_feat;
    feat[13] = wake_flag;
    feat[14] = alb_luma;
    feat[15] = static_safe_f;
}

namespace detail {

template<bool UseFp16>
ACG_HD ACG_ALWAYS_INLINE void store_kpcn2_remod(
    const Kpcn2Params& p, std::size_t idx, const acg_svgf::GBufferPixel& gb,
    float irrad_r, float irrad_g, float irrad_b, bool exact_fp32_albedo = false) noexcept {
    float out_r = irrad_r, out_g = irrad_g, out_b = irrad_b;
    if (gb.demodulate) {
        if constexpr (UseFp16) {
            if (exact_fp32_albedo) {
                out_r *= gb.ar; out_g *= gb.ag; out_b *= gb.ab;
            } else {
                out_r *= acg_svgf_cuda::gpu_round_fp16_clamped(gb.ar);
                out_g *= acg_svgf_cuda::gpu_round_fp16_clamped(gb.ag);
                out_b *= acg_svgf_cuda::gpu_round_fp16_clamped(gb.ab);
            }
        } else {
            (void)exact_fp32_albedo;
            out_r *= gb.ar; out_g *= gb.ag; out_b *= gb.ab;
        }
    }
    const bool add_ball_spec = (p.ball_reproj == 8) && (p.ball_temporal != 0) &&
        (p.direct_hist != nullptr) && (gb.mesh_id >= 100) && (gb.is_glass == 0u) && (gb.demodulate != 0u);
    if (p.direct_hist != nullptr &&
        (add_ball_spec ||
         acg_svgf_cuda::gpu_is_direct_px(gb.mesh_id, gb.ny, p.direct_hist,
                                         p.direct_mid_mask, p.direct_timber_top_only))) {
        const acg_svgf::DirectHist d = p.direct_hist[idx];
        out_r += d.r; out_g += d.g; out_b += d.b;
    }
    if (p.additive_rgb != nullptr) {
        out_r += p.additive_rgb[3 * idx + 0];
        out_g += p.additive_rgb[3 * idx + 1];
        out_b += p.additive_rgb[3 * idx + 2];
    }
    if (p.out_rgb8 != nullptr) {
        p.out_rgb8[3 * idx + 0] = acg_svgf_cuda::gpu_display_byte(out_r);
        p.out_rgb8[3 * idx + 1] = acg_svgf_cuda::gpu_display_byte(out_g);
        p.out_rgb8[3 * idx + 2] = acg_svgf_cuda::gpu_display_byte(out_b);
    } else if (p.linear_rgb != nullptr) {
        p.linear_rgb[3 * idx + 0] = out_r;
        p.linear_rgb[3 * idx + 1] = out_g;
        p.linear_rgb[3 * idx + 2] = out_b;
    }
}

} // namespace detail

// Pure ACG_HD per-pixel KPCN2 bilateral apply (shared by CUDA __global__ and host/EMU for 0-LSB parity).
// Uses single-pass online flash-softmax (0 local arrays, 0 spill, <= 56r on sm_90).
template<bool UseFp16 = false, int Step = 1, bool WriteHist = false, bool FuseRemod = false, bool SoaOnly = false>
ACG_HD inline void kpcn2_apply_pixel(int x, int y, const Kpcn2Params& p) noexcept {
    static_assert(Step == 1 || Step == 2 || Step == 4, "KPCN2 Step must be 1, 2, or 4");
    constexpr int kScaleIdx = (Step == 1) ? 0 : ((Step == 2) ? 1 : 2);

    if (x < 0 || x >= p.w || y < 0 || y >= p.h) return;

    const std::size_t sw = static_cast<std::size_t>(p.w);
    const std::size_t idx = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(x);
    const bool use_compact_geom = (p.geom != nullptr && p.mesh_id != nullptr && p.flags != nullptr);
    const std::uint8_t gflags = p.guard_flags;
    const bool guard_geom = (gflags & kKpcn2GuardGeom) != 0u;
    const bool guard_sym_sig = (gflags & kKpcn2GuardSymSig) != 0u;
    const bool guard_chroma = (gflags & kKpcn2GuardChroma) != 0u;
    const bool write_final_var = (gflags & kKpcn2WriteFinalVar) != 0u;

    std::int16_t mid = -1;
    std::uint8_t flg = 0u;
    bool active_px = false;
    float cnx_raw = 0.f, cny_raw = 0.f, cnz_raw = 0.f, cdep_raw = 0.f;
    if (use_compact_geom) {
        mid = p.mesh_id[idx];
        flg = p.flags[idx];
        active_px = ((flg & 2u) == 0u) && (mid >= 0) && (mid < 29);
    } else {
        const acg_svgf::GBufferPixel gb0 = p.gbuf[idx];
        mid = gb0.mesh_id;
        flg = (p.flags != nullptr)
            ? p.flags[idx]
            : static_cast<std::uint8_t>((gb0.demodulate ? 1u : 0u) | (gb0.is_glass ? 2u : 0u));
        active_px = is_kpcn_active(gb0);
        cnx_raw = gb0.nx; cny_raw = gb0.ny; cnz_raw = gb0.nz; cdep_raw = gb0.depth;
    }

    const auto* const src_col = static_cast<const acg_svgf_cuda::GpuWorkingColor<UseFp16>*>(p.src_col);
    auto sanitize_src_var = [&](std::size_t k) noexcept -> float {
        if (p.src_var == nullptr) return 0.f;
        const float v = p.src_var[k];
        return (kpcn_isfinite(v) && v > 0.f) ? kpcn_min(v, 1.0e6f) : 0.f;
    };

    // 1. Strict 100% bypass on glass, miss (<0), emissive EdgeLamp/Halo/Lamp (29/30/31), and all balls (>=100).
    //    Early return keeps ball/glass micro-filter register live ranges disjoint from bilateral loop.
    if (!active_px) {
        if constexpr (FuseRemod) {
            if (write_final_var && p.dst_var != nullptr && p.src_var != nullptr) {
                p.dst_var[idx] = sanitize_src_var(idx);
            }
            const acg_svgf::GBufferPixel gb = p.gbuf[idx];
            if (p.next_hist != nullptr &&
                (mid == 29 || mid == 30 ||
                 (p.glass_temporal != 0 && (flg & 2u) != 0u) ||
                 (p.ball_temporal != 0 && mid >= 100 && (flg & 2u) == 0u))) {
                float out_r = 0.f, out_g = 0.f, out_b = 0.f;
                if (p.ball_reproj >= 4 && p.glass_temporal != 0 && (flg & 2u) != 0u &&
                    acg_scene_detail::is_glass_mesh_id(mid) && p.geom != nullptr &&
                    p.mesh_id != nullptr && p.flags != nullptr) {
                    acg_svgf_cuda::gpu_eval_ball_glass_micro_filter(
                        x, y, p.w, p.h, idx, mid, p.next_hist, p.geom, p.mesh_id, p.flags,
                        out_r, out_g, out_b);
                } else if (p.ball_reproj >= 5 && p.ball_temporal != 0 && (flg & 2u) == 0u &&
                           mid >= 100 && p.geom != nullptr &&
                           p.mesh_id != nullptr && p.flags != nullptr) {
                    acg_svgf_cuda::gpu_eval_ball_opaque_micro_filter(
                        x, y, p.w, p.h, idx, mid, p.next_hist, p.geom, p.mesh_id, p.flags,
                        p.gbuf, p.ball_micro_scale, out_r, out_g, out_b, p.ball_reproj);
                } else {
                    const acg_svgf::HistoryPixel nh = p.next_hist[idx];
                    out_r = nh.r; out_g = nh.g; out_b = nh.b;
                }
                detail::store_kpcn2_remod<UseFp16>(p, idx, gb, out_r, out_g, out_b, true);
                return;
            }
            const acg_svgf::AtrousColor cc = acg_svgf_cuda::unpack_gpu_color(src_col[idx]);
            detail::store_kpcn2_remod<UseFp16>(p, idx, gb, cc.r, cc.g, cc.b, false);
            return;
        } else {
            auto* const dst_col = static_cast<acg_svgf_cuda::GpuWorkingColor<UseFp16>*>(p.dst_col);
            if (dst_col != nullptr) dst_col[idx] = src_col[idx];
            if (p.dst_var != nullptr && p.src_var != nullptr) p.dst_var[idx] = sanitize_src_var(idx);
            if constexpr (WriteHist) {
                if (p.next_hist != nullptr) {
                    if (mid == 29 || mid == 30 ||
                        (p.glass_temporal != 0 && (flg & 2u) != 0u) ||
                        (p.ball_temporal != 0 && mid >= 100 && (flg & 2u) == 0u)) {
                        // Keep exact FP32 Pass-2 temporal EMA untouched.
                    } else {
                        const bool eff_static_safe = (p.static_safe != nullptr && p.static_safe[idx] != 0u &&
                            (!p.disocclude || (p.disocclude[idx] & (acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover)) == 0u));
                        if (!eff_static_safe || mid < 0 || mid >= 100 || (flg & 2u) != 0u) {
                            const acg_svgf::AtrousColor cc = acg_svgf_cuda::unpack_gpu_color(src_col[idx]);
                            p.next_hist[idx].r = cc.r;
                            p.next_hist[idx].g = cc.g;
                            p.next_hist[idx].b = cc.b;
                        }
                    }
                }
            }
            return;
        }
    }

    // 2. Active static surface pixel (0 <= mid < 29 && !is_glass): 3x3 dilated bilateral softmax.
    const acg_svgf::AtrousColor cc = acg_svgf_cuda::unpack_gpu_color(src_col[idx]);
    const float cr = kpcn_isfinite(cc.r) ? kpcn_clamp(cc.r, 0.f, 1.0e4f) : 0.f;
    const float cg = kpcn_isfinite(cc.g) ? kpcn_clamp(cc.g, 0.f, 1.0e4f) : 0.f;
    const float cb = kpcn_isfinite(cc.b) ? kpcn_clamp(cc.b, 0.f, 1.0e4f) : 0.f;
    const float clum = kpcn_isfinite(cc.lum) ? kpcn_clamp(cc.lum, 0.f, 1.0e4f)
                                             : acg_svgf_cuda::gpu_luma(cr, cg, cb);
    const float cvar = (p.src_var != nullptr && kpcn_isfinite(p.src_var[idx]) && p.src_var[idx] > 0.f)
                           ? kpcn_min(p.src_var[idx], 1.0e6f) : 0.f;

    // Respect SVGF moving-ball silhouette/contact ring, coarse adaptive-skip flags, and
    // optional stationary-ball 4-neighbor rim bypass so dilated KPCN2 passes never smear Felt
    // into ball DoF silhouettes:
    //   - ring_tag & 0x20u (2-px moving-ball silhouette ring): bypass all KPCN2 scales
    //   - Step >= 2 && ((flg & 0x10u) || (ring_tag & 0x1Fu)): bypass coarse dilated scales
    //   - kKpcn2GuardGeom && mid == 0: bypass if any 4-cardinal neighbor is a ball (mesh_id >= 100)
    //   - kKpcn2GuardRimBidir && mid == 0: bypass if any 8-neighbor is a ball, and exclude ball-adjacent
    //     Felt neighbors inside the bilateral loop so outer Felt cannot pull rim spikes at Step=1,2,4
    const std::uint8_t rtag = (p.ring_tag != nullptr && mid == 0) ? p.ring_tag[idx] : static_cast<std::uint8_t>(0u);
    bool skip_scale =
        ((rtag & 0x20u) != 0u) ||
        ((Step >= 2) && (((flg & 0x10u) != 0u) || ((rtag & 0x1Fu) != 0u)));
    const bool use_precomp_ball_adj = use_compact_geom && (p.flags_has_ball_adj != 0u);
    auto nb_is_ball = [&](std::size_t k) noexcept -> bool {
        return (p.mesh_id != nullptr ? p.mesh_id[k] : p.gbuf[k].mesh_id) >= 100;
    };
    auto nb4_has_ball = [&](int px, int py, std::size_t pi) noexcept -> bool {
        return (px > 0 && nb_is_ball(pi - 1u)) ||
               (px + 1 < p.w && nb_is_ball(pi + 1u)) ||
               (py > 0 && nb_is_ball(pi - sw)) ||
               (py + 1 < p.h && nb_is_ball(pi + sw));
    };
    const bool guard_rim_felt = ((gflags & kKpcn2GuardRimBidir) != 0u) && (mid == 0);
    if (!skip_scale && ((guard_geom && mid == 0) || guard_rim_felt)) {
        // When SVGF Pass 2 populated p.flags (flags_has_ball_adj != 0):
        //   - bit 0x40u is exact 4-cardinal ball adjacency for mid==0
        //   - bit 0x08u (uniform_3x3) implies all 8 neighbors have mesh_id==0 (zero diagonal ball neighbors)
        bool adj_ball = use_precomp_ball_adj
            ? ((flg & 0x40u) != 0u)
            : nb4_has_ball(x, y, idx);
        if (!adj_ball && guard_rim_felt && (!use_precomp_ball_adj || (flg & 0x08u) == 0u)) {
            adj_ball =
                (y > 0 && x > 0 && nb_is_ball(idx - sw - 1u)) ||
                (y > 0 && x + 1 < p.w && nb_is_ball(idx - sw + 1u)) ||
                (y + 1 < p.h && x > 0 && nb_is_ball(idx + sw - 1u)) ||
                (y + 1 < p.h && x + 1 < p.w && nb_is_ball(idx + sw + 1u));
        }
        if (adj_ball) {
            skip_scale = true;
        }
    }
    if (skip_scale) {
        if constexpr (FuseRemod) {
            if (write_final_var && p.dst_var != nullptr && p.src_var != nullptr) {
                p.dst_var[idx] = cvar;
            }
            detail::store_kpcn2_remod<UseFp16>(p, idx, p.gbuf[idx], cr, cg, cb, false);
        } else {
            auto* const dst_col = static_cast<acg_svgf_cuda::GpuWorkingColor<UseFp16>*>(p.dst_col);
            if (dst_col != nullptr) dst_col[idx] = src_col[idx];
            if (p.dst_var != nullptr && p.src_var != nullptr) p.dst_var[idx] = cvar;
        }
        return;
    }

    float out_r = cr, out_g = cg, out_b = cb, out_var = cvar;

    const bool has_logits = SoaOnly ? (p.logits_soa != nullptr) : (p.logits_soa != nullptr || p.logits != nullptr);
    if (has_logits) {
        if (use_compact_geom) {
            const acg_svgf::AtrousGeom cg0 = p.geom[idx];
            cnx_raw = cg0.nx; cny_raw = cg0.ny; cnz_raw = cg0.nz; cdep_raw = cg0.depth;
        }
        const float cnx = kpcn_isfinite(cnx_raw) ? cnx_raw : 0.f;
        const float cny = kpcn_isfinite(cny_raw) ? cny_raw : 0.f;
        const float cnz = kpcn_isfinite(cnz_raw) ? cnz_raw : 0.f;
        const float cdep = kpcn_isfinite(cdep_raw) ? kpcn_clamp(cdep_raw, 0.f, 1.0e4f) : 0.f;
        const float gz = kpcn_min(compute_kpcn2_grad_z(p.gbuf, p.grad_z, p.w, p.h, x, y, mid, cdep), 1.0e4f);

        std::uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
        if constexpr (SoaOnly) {
            const std::size_t np = sw * static_cast<std::size_t>(p.h);
            const std::uint32_t* const base =
                p.logits_soa + static_cast<std::size_t>(kScaleIdx * kV2LogitPlanesPerScale) * np + idx;
            w0 = base[0];
            w1 = base[np];
            w2 = base[2u * np];
        } else if (p.logits_soa != nullptr) {
            const std::size_t np = sw * static_cast<std::size_t>(p.h);
            const std::uint32_t* const base =
                p.logits_soa + static_cast<std::size_t>(kScaleIdx * kV2LogitPlanesPerScale) * np + idx;
            w0 = base[0];
            w1 = base[np];
            w2 = base[2u * np];
        } else {
            constexpr int kLogitOff = kScaleIdx * 10;
            const std::int8_t* const qrow = p.logits[idx].v;
            w0 = pack_i8x4(qrow[kLogitOff + 0], qrow[kLogitOff + 1], qrow[kLogitOff + 2], qrow[kLogitOff + 3]);
            w1 = pack_i8x4(qrow[kLogitOff + 4], qrow[kLogitOff + 5], qrow[kLogitOff + 6], qrow[kLogitOff + 7]);
            w2 = pack_i8x4(qrow[kLogitOff + 8], qrow[kLogitOff + 9], qrow[30], qrow[31]);
        }

        const bool guard_cross = ((gflags & kKpcn2GuardCrossScene) != 0u) &&
            ((p.is_s1_canon != 0u) ||
             !acg_svgf_cuda::gpu_is_direct_px(
                 mid, cny, p.direct_hist, p.direct_mid_mask, p.direct_timber_top_only));

        float beta_l = kpcn_softplus(dequantize_kpcn2_logit(unpack_i8_lane(w2, 1)));
        if (guard_cross) {
            beta_l = kpcn_max(beta_l, 0.22f);
        }
        const float beta_n = kV2BetaNScale * kpcn_softplus(dequantize_kpcn2_logit(unpack_i8_lane(w2, 2)));
        const float beta_z = kV2BetaZScale * kpcn_softplus(dequantize_kpcn2_logit(unpack_i8_lane(w2, 3)));

        const float inv_sig_l = beta_l / (sqrtf(cvar) + 1.0e-4f);
        const float inv_sig_z = beta_z / (gz * static_cast<float>(Step) + 1.0e-4f);
        const bool track_var = (!FuseRemod) || (write_final_var && p.dst_var != nullptr);

        // Single-pass online flash-softmax anchored at center tap k=4 (dx=0, dy=0).
        const float center_logit = dequantize_kpcn2_logit(unpack_i8_lane(w1, 0));
        float m_max = center_logit;
        float sum_w = 1.0f;
        float sum_r = cr;
        float sum_g = cg;
        float sum_b = cb;
        float sum_v = cvar;

        const bool fast_rim_nb4 = guard_rim_felt && use_precomp_ball_adj;
        const bool fallback_rim_nb4 = guard_rim_felt && !use_precomp_ball_adj;

        #pragma unroll 1
        for (int dy = -1; dy <= 1; ++dy) {
            const int ny = y + dy * Step;
            if (ny < 0 || ny >= p.h) continue;
            const std::size_t row_off = static_cast<std::size_t>(ny) * sw;
            const int ky_off = (dy + 1) * 3;
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                const int nx = x + dx * Step;
                if (nx < 0 || nx >= p.w) continue;
                const std::size_t ni = row_off + static_cast<std::size_t>(nx);

                float nnx = 0.f, nny = 0.f, nnz = 0.f, ndep_raw = 0.f;
                if (use_compact_geom) {
                    const std::uint8_t nflg = p.flags[ni];
                    if (p.mesh_id[ni] != mid || (nflg & 2u) != 0u || (fast_rim_nb4 && (nflg & 0x40u) != 0u)) continue;
                    const acg_svgf::AtrousGeom ng = p.geom[ni];
                    nnx = ng.nx; nny = ng.ny; nnz = ng.nz; ndep_raw = ng.depth;
                } else {
                    const acg_svgf::GBufferPixel ngb = p.gbuf[ni];
                    if (ngb.is_glass != 0u || ngb.mesh_id != mid) continue;
                    nnx = ngb.nx; nny = ngb.ny; nnz = ngb.nz; ndep_raw = ngb.depth;
                }

                if (fallback_rim_nb4 && nb4_has_ball(nx, ny, ni)) continue;

                const float ndot = kpcn_clamp(cnx * nnx + cny * nny + cnz * nnz, 0.f, 1.f);
                if (guard_geom && ndot < 0.80f) continue;
                const float ndep = kpcn_isfinite(ndep_raw) ? kpcn_clamp(ndep_raw, 0.f, 1.0e4f) : cdep;
                const float z_diff = fabsf(ndep - cdep);

                const acg_svgf::AtrousColor nc = acg_svgf_cuda::unpack_gpu_color(src_col[ni]);
                const float nr = kpcn_isfinite(nc.r) ? kpcn_clamp(nc.r, 0.f, 1.0e4f) : 0.f;
                const float ng = kpcn_isfinite(nc.g) ? kpcn_clamp(nc.g, 0.f, 1.0e4f) : 0.f;
                const float nb = kpcn_isfinite(nc.b) ? kpcn_clamp(nc.b, 0.f, 1.0e4f) : 0.f;
                const float nlum = kpcn_isfinite(nc.lum) ? kpcn_clamp(nc.lum, 0.f, 1.0e4f)
                                                         : acg_svgf_cuda::gpu_luma(nr, ng, nb);

                float nv = 0.f;
                float inv_sig_ij = inv_sig_l;
                if (guard_sym_sig) {
                    if (p.src_var != nullptr) {
                        const float raw_nv = p.src_var[ni];
                        if (kpcn_isfinite(raw_nv) && raw_nv > 0.f) {
                            nv = kpcn_min(raw_nv, 1.0e6f);
                        }
                    }
                    if (nv > cvar) {
                        inv_sig_ij = beta_l / (sqrtf(nv) + 1.0e-4f);
                    }
                }

                const int k = ky_off + (dx + 1);
                float q_k = dequantize_kpcn2_logit(extract_kpcn2_spatial_q(w0, w1, w2, k));
                if constexpr (Step >= 2) {
                    const float nb_q_cap = center_logit + 0.5f;
                    if (guard_cross && q_k > nb_q_cap) {
                        q_k = nb_q_cap;
                    }
                }
                const float d_lum = fabsf(nlum - clum);
                const float d_col = guard_chroma
                    ? (0.5f * d_lum + 0.5f * kpcn_max(fabsf(nr - cr), kpcn_max(fabsf(ng - cg), fabsf(nb - cb))))
                    : d_lum;
                const float lk = q_k
                                 - d_col * inv_sig_ij
                                 - beta_n * (1.0f - ndot)
                                 - z_diff * inv_sig_z;

                if (lk > m_max) {
                    const float sc = expf(kpcn_clamp(m_max - lk, -40.f, 0.f));
                    sum_w *= sc;
                    sum_r *= sc;
                    sum_g *= sc;
                    sum_b *= sc;
                    if (track_var) sum_v *= (sc * sc);
                    m_max = lk;
                    sum_w += 1.0f;
                    sum_r += nr;
                    sum_g += ng;
                    sum_b += nb;
                    if (track_var) {
                        if (!guard_sym_sig && p.src_var != nullptr) {
                            const float raw_nv = p.src_var[ni];
                            if (kpcn_isfinite(raw_nv) && raw_nv > 0.f) {
                                nv = kpcn_min(raw_nv, 1.0e6f);
                            }
                        }
                        sum_v += nv;
                    }
                } else {
                    const float diff = lk - m_max;
                    if (diff > -24.f) {
                        const float wk = expf(diff);
                        sum_w += wk;
                        sum_r = fmaf(wk, nr, sum_r);
                        sum_g = fmaf(wk, ng, sum_g);
                        sum_b = fmaf(wk, nb, sum_b);
                        if (track_var) {
                            if (!guard_sym_sig && p.src_var != nullptr) {
                                const float raw_nv = p.src_var[ni];
                                if (kpcn_isfinite(raw_nv) && raw_nv > 0.f) {
                                    nv = kpcn_min(raw_nv, 1.0e6f);
                                }
                            }
                            sum_v = fmaf(wk * wk, nv, sum_v);
                        }
                    }
                }
            }
        }

        const float inv_w = 1.0f / sum_w;
        out_r = sum_r * inv_w;
        out_g = sum_g * inv_w;
        out_b = sum_b * inv_w;
        if (track_var) {
            out_var = sum_v * (inv_w * inv_w);
        }
    }

    if constexpr (FuseRemod) {
        if (write_final_var && p.dst_var != nullptr) {
            p.dst_var[idx] = out_var;
        }
        detail::store_kpcn2_remod<UseFp16>(p, idx, p.gbuf[idx], out_r, out_g, out_b, false);
    } else {
        auto* const dst_col = static_cast<acg_svgf_cuda::GpuWorkingColor<UseFp16>*>(p.dst_col);
        if (dst_col != nullptr) {
            acg_svgf_cuda::pack_gpu_color(dst_col + idx, out_r, out_g, out_b,
                                          acg_svgf_cuda::gpu_luma(out_r, out_g, out_b));
        }
        if (p.dst_var != nullptr) {
            p.dst_var[idx] = out_var;
        }
    }

    if constexpr (WriteHist) {
        if (p.next_hist != nullptr) {
            const bool eff_static_safe = (p.static_safe != nullptr && p.static_safe[idx] != 0u &&
                (!p.disocclude || (p.disocclude[idx] & (acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover)) == 0u));
            if (p.use_ring_no_l0_wb != 0u && p.ring_tag != nullptr && mid == 0 &&
                (p.ring_tag[idx] & 0x1Fu) != 0u) {
                // Keep Pass-2 co-moving indirect EMA on moving-ball Felt ring (no recursive L0 blur).
            } else if (!eff_static_safe) {
                p.next_hist[idx].r = out_r;
                p.next_hist[idx].g = out_g;
                p.next_hist[idx].b = out_b;
            }
        }
    }
}

#ifdef __CUDACC__

// KPCN2 Kernel 1: Pure Hopper sm_90 Tensor Core Encoder (16 -> 32 -> 32 -> 32)
// Emits 32 int8 logits/pixel (fixed scale 1/16) to p.logits using coalesced 128-bit stores.
// Static SMEM: 8,192 + 6,144 + 12,288 = 26,624 bytes (26.0 KB <= 28 KB), <= 96r, 0/0 spill.
template<bool UseFp16 = false>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_kpcn2_pred_kernel(const ACG_GRID_CONSTANT Kpcn2Params p) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const int tile_x0 = static_cast<int>(blockIdx.x) * kTileW;
    const int tile_y0 = static_cast<int>(blockIdx.y) * kTileH;
    const int lx = tid & 15;     // 0..15
    const int ly = tid >> 4;     // 0..7
    const int out_x = tile_x0 + lx;
    const int out_y = tile_y0 + ly;
    const bool out_in_bounds = (out_x < p.w && out_y < p.h);

    bool out_active = false;
    if (out_in_bounds) {
        const std::size_t out_idx = static_cast<std::size_t>(out_y) * static_cast<std::size_t>(p.w) +
                                    static_cast<std::size_t>(out_x);
        out_active = is_kpcn_active(p.gbuf[out_idx]);
    }

    // Fast CTA early-exit when 100% of the 16x8 output tile is bypassed.
    if (!__syncthreads_or(out_active ? 1 : 0)) {
        return;
    }

    union alignas(16) SharedBufA {
        std::uint32_t in_feat[kInPx][8];   // 240 * 32B = 7,680 B
        std::uint32_t dw2_out[kOutPx][16]; // 128 * 64B = 8,192 B
    };
    union alignas(16) SharedBufB {
        std::uint32_t dw1_out[kL1Pad][8];          // 192 * 32B = 6,144 B
        std::int8_t   qlogits[kOutPx][kV2OutChannels]; // 128 * 32B = 4,096 B
    };
    __shared__ SharedBufA s_a;
    __shared__ SharedBufB s_b;
    alignas(16) __shared__ std::uint32_t s_h1[kL1Pad][16]; // 192 * 64B = 12,288 B

    const KpcnV2DeviceWeights* __restrict__ w = p.weights;

    // ---- Phase 1: Cooperative load 20x12 input feature halo into s_a.in_feat ----
    for (int idx = tid; idx < kInPx; idx += 128) {
        const int iy = idx / kInW;
        const int ix = idx - iy * kInW;
        const int gx = kpcn_clamp_i(tile_x0 + ix - 2, 0, p.w - 1);
        const int gy = kpcn_clamp_i(tile_y0 + iy - 2, 0, p.h - 1);
        float feat[kInChannels];
        extract_kpcn2_features<UseFp16>(p, gx, gy, feat);
        #pragma unroll
        for (int cp = 0; cp < 8; ++cp) {
            s_a.in_feat[idx][cp] = pack_f32x2_to_h2_bits(feat[2 * cp], feat[2 * cp + 1]);
        }
    }
    __syncthreads();

    // ---- Phase 2A: Layer 1 Depthwise 3x3 (16 ch, replicate-border exact) -> s_b.dw1_out ----
    for (int idx = tid; idx < kL1Pad; idx += 128) {
        if (idx >= kL1Px) {
            #pragma unroll
            for (int cp = 0; cp < 8; ++cp) s_b.dw1_out[idx][cp] = 0u;
            continue;
        }
        const int l1_y = idx / kL1W;
        const int l1_x = idx - l1_y * kL1W;
        const int raw_gx = tile_x0 + l1_x - 1;
        const int raw_gy = tile_y0 + l1_y - 1;
        const int cl_x = l1_x + (kpcn_clamp_i(raw_gx, 0, p.w - 1) - raw_gx);
        const int cl_y = l1_y + (kpcn_clamp_i(raw_gy, 0, p.h - 1) - raw_gy);
        const int cx = cl_x + 1;
        const int cy = cl_y + 1;

        #pragma unroll 1
        for (int cp = 0; cp < 8; ++cp) {
            const int c0 = 2 * cp;
            const int c1 = c0 + 1;
            float acc0 = 0.f, acc1 = 0.f;
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                const int row_base = (cy + dy) * kInW + cx;
                const int ky_off = (dy + 1) * 3;
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    const int k = ky_off + (dx + 1);
                    float f0, f1;
                    unpack_h2_to_f32x2(s_a.in_feat[row_base + dx][cp], f0, f1);
                    acc0 = fmaf(f0, w->dw1_w[c0 * 9 + k], acc0);
                    acc1 = fmaf(f1, w->dw1_w[c1 * 9 + k], acc1);
                }
            }
            s_b.dw1_out[idx][swiz16(idx, cp)] = pack_f32x2_to_h2_bits(acc0, acc1);
        }
    }
    __syncthreads();

    // ---- Phase 2B: Layer 1 Pointwise 1x1 (16 -> 32) via mma.sync.m16n8k16 + ReLU -> s_h1 ----
    for (int m_tile = warp; m_tile < 12; m_tile += 4) {
        const int m_base = m_tile * 16;
        const int r0 = m_base + g;
        const int r1 = m_base + g + 8;
        const std::uint32_t a0 = s_b.dw1_out[r0][swiz16(r0, t)];
        const std::uint32_t a1 = s_b.dw1_out[r1][swiz16(r1, t)];
        const std::uint32_t a2 = s_b.dw1_out[r0][swiz16(r0, t + 4)];
        const std::uint32_t a3 = s_b.dw1_out[r1][swiz16(r1, t + 4)];

        #pragma unroll 1
        for (int n_blk = 0; n_blk < 4; ++n_blk) {
            const int n_base = n_blk * 8;
            const int w_row = n_base + g;
            const std::uint32_t b0 = w->pw1_w_h2[w_row * 8 + t];
            const std::uint32_t b1 = w->pw1_w_h2[w_row * 8 + t + 4];
            const float bias0 = w->pw1_b[n_base + 2 * t];
            const float bias1 = w->pw1_b[n_base + 2 * t + 1];
            float d0 = bias0, d1 = bias1, d2 = bias0, d3 = bias1;
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            d0 = d0 > 0.f ? d0 : 0.f;
            d1 = d1 > 0.f ? d1 : 0.f;
            d2 = d2 > 0.f ? d2 : 0.f;
            d3 = d3 > 0.f ? d3 : 0.f;
            const int col_h2 = n_blk * 4 + t;
            s_h1[r0][swiz32(r0, col_h2)] = pack_f32x2_to_h2_bits(d0, d1);
            s_h1[r1][swiz32(r1, col_h2)] = pack_f32x2_to_h2_bits(d2, d3);
        }
    }
    __syncthreads();

    // ---- Phase 3: Layer 2 Depthwise 3x3 (32 ch) -> s_a.dw2_out ----
    {
        const int cx = lx + 1;
        const int cy = ly + 1;
        #pragma unroll 1
        for (int cp = 0; cp < 16; ++cp) {
            const int c0 = 2 * cp;
            const int c1 = c0 + 1;
            float acc0 = 0.f, acc1 = 0.f;
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                const int row_base = (cy + dy) * kL1W + cx;
                const int ky_off = (dy + 1) * 3;
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    const int k = ky_off + (dx + 1);
                    const int h1_row = row_base + dx;
                    float f0, f1;
                    unpack_h2_to_f32x2(s_h1[h1_row][swiz32(h1_row, cp)], f0, f1);
                    acc0 = fmaf(f0, w->dw2_w[c0 * 9 + k], acc0);
                    acc1 = fmaf(f1, w->dw2_w[c1 * 9 + k], acc1);
                }
            }
            s_a.dw2_out[tid][swiz32(tid, cp)] = pack_f32x2_to_h2_bits(acc0, acc1);
        }
    }
    __syncthreads();

    // ---- Phase 4: Fused Register-Chained Layer 2 PW (32->32 + skip + ReLU) + Layer 3 PW (32->32) ----
    for (int m_tile = warp; m_tile < 8; m_tile += 4) {
        const int m_base = m_tile * 16;
        const int r0 = m_base + g;
        const int r1 = m_base + g + 8;
        const int h1_r0 = ((r0 >> 4) + 1) * kL1W + ((r0 & 15) + 1);
        const int h1_r1 = ((r1 >> 4) + 1) * kL1W + ((r1 & 15) + 1);

        const std::uint32_t a2_00 = s_a.dw2_out[r0][swiz32(r0, t)];
        const std::uint32_t a2_01 = s_a.dw2_out[r1][swiz32(r1, t)];
        const std::uint32_t a2_02 = s_a.dw2_out[r0][swiz32(r0, t + 4)];
        const std::uint32_t a2_03 = s_a.dw2_out[r1][swiz32(r1, t + 4)];
        const std::uint32_t a2_10 = s_a.dw2_out[r0][swiz32(r0, t + 8)];
        const std::uint32_t a2_11 = s_a.dw2_out[r1][swiz32(r1, t + 8)];
        const std::uint32_t a2_12 = s_a.dw2_out[r0][swiz32(r0, t + 12)];
        const std::uint32_t a2_13 = s_a.dw2_out[r1][swiz32(r1, t + 12)];

        float z0_0 = w->pw3_b[2 * t],      z0_1 = w->pw3_b[2 * t + 1];
        float z0_2 = z0_0,                 z0_3 = z0_1;
        float z1_0 = w->pw3_b[8 + 2 * t],  z1_1 = w->pw3_b[8 + 2 * t + 1];
        float z1_2 = z1_0,                 z1_3 = z1_1;
        float z2_0 = w->pw3_b[16 + 2 * t], z2_1 = w->pw3_b[16 + 2 * t + 1];
        float z2_2 = z2_0,                 z2_3 = z2_1;
        float z3_0 = w->pw3_b[24 + 2 * t], z3_1 = w->pw3_b[24 + 2 * t + 1];
        float z3_2 = z3_0,                 z3_3 = z3_1;

        #pragma unroll
        for (int k3_blk = 0; k3_blk < 2; ++k3_blk) {
            std::uint32_t a3_0, a3_1, a3_2, a3_3;
            {
                const int n_blk = 2 * k3_blk;
                const int n_base = n_blk * 8;
                float s0_lo, s0_hi, s1_lo, s1_hi;
                unpack_h2_to_f32x2(s_h1[h1_r0][swiz32(h1_r0, n_blk * 4 + t)], s0_lo, s0_hi);
                unpack_h2_to_f32x2(s_h1[h1_r1][swiz32(h1_r1, n_blk * 4 + t)], s1_lo, s1_hi);
                const float b2_0 = w->pw2_b[n_base + 2 * t];
                const float b2_1 = w->pw2_b[n_base + 2 * t + 1];
                float d0 = b2_0 + s0_lo, d1 = b2_1 + s0_hi;
                float d2 = b2_0 + s1_lo, d3 = b2_1 + s1_hi;
                const int w_row = n_base + g;
                mma_m16n8k16_f16_f32(
                    d0, d1, d2, d3, a2_00, a2_01, a2_02, a2_03,
                    w->pw2_w_h2[w_row * 16 + t], w->pw2_w_h2[w_row * 16 + t + 4],
                    d0, d1, d2, d3);
                mma_m16n8k16_f16_f32(
                    d0, d1, d2, d3, a2_10, a2_11, a2_12, a2_13,
                    w->pw2_w_h2[w_row * 16 + 8 + t], w->pw2_w_h2[w_row * 16 + 12 + t],
                    d0, d1, d2, d3);
                d0 = d0 > 0.f ? d0 : 0.f;
                d1 = d1 > 0.f ? d1 : 0.f;
                d2 = d2 > 0.f ? d2 : 0.f;
                d3 = d3 > 0.f ? d3 : 0.f;
                a3_0 = pack_f32x2_to_h2_bits(d0, d1);
                a3_1 = pack_f32x2_to_h2_bits(d2, d3);
            }
            {
                const int n_blk = 2 * k3_blk + 1;
                const int n_base = n_blk * 8;
                float s0_lo, s0_hi, s1_lo, s1_hi;
                unpack_h2_to_f32x2(s_h1[h1_r0][swiz32(h1_r0, n_blk * 4 + t)], s0_lo, s0_hi);
                unpack_h2_to_f32x2(s_h1[h1_r1][swiz32(h1_r1, n_blk * 4 + t)], s1_lo, s1_hi);
                const float b2_0 = w->pw2_b[n_base + 2 * t];
                const float b2_1 = w->pw2_b[n_base + 2 * t + 1];
                float d0 = b2_0 + s0_lo, d1 = b2_1 + s0_hi;
                float d2 = b2_0 + s1_lo, d3 = b2_1 + s1_hi;
                const int w_row = n_base + g;
                mma_m16n8k16_f16_f32(
                    d0, d1, d2, d3, a2_00, a2_01, a2_02, a2_03,
                    w->pw2_w_h2[w_row * 16 + t], w->pw2_w_h2[w_row * 16 + t + 4],
                    d0, d1, d2, d3);
                mma_m16n8k16_f16_f32(
                    d0, d1, d2, d3, a2_10, a2_11, a2_12, a2_13,
                    w->pw2_w_h2[w_row * 16 + 8 + t], w->pw2_w_h2[w_row * 16 + 12 + t],
                    d0, d1, d2, d3);
                d0 = d0 > 0.f ? d0 : 0.f;
                d1 = d1 > 0.f ? d1 : 0.f;
                d2 = d2 > 0.f ? d2 : 0.f;
                d3 = d3 > 0.f ? d3 : 0.f;
                a3_2 = pack_f32x2_to_h2_bits(d0, d1);
                a3_3 = pack_f32x2_to_h2_bits(d2, d3);
            }

            // Layer 3 PW (32 -> 32): 4 n-blocks (ch 0..7, 8..15, 16..23, 24..31).
            const int k3_h2 = k3_blk * 8;
            mma_m16n8k16_f16_f32(
                z0_0, z0_1, z0_2, z0_3, a3_0, a3_1, a3_2, a3_3,
                w->pw3_w_h2[g * 16 + k3_h2 + t], w->pw3_w_h2[g * 16 + k3_h2 + t + 4],
                z0_0, z0_1, z0_2, z0_3);
            mma_m16n8k16_f16_f32(
                z1_0, z1_1, z1_2, z1_3, a3_0, a3_1, a3_2, a3_3,
                w->pw3_w_h2[(8 + g) * 16 + k3_h2 + t], w->pw3_w_h2[(8 + g) * 16 + k3_h2 + t + 4],
                z1_0, z1_1, z1_2, z1_3);
            mma_m16n8k16_f16_f32(
                z2_0, z2_1, z2_2, z2_3, a3_0, a3_1, a3_2, a3_3,
                w->pw3_w_h2[(16 + g) * 16 + k3_h2 + t], w->pw3_w_h2[(16 + g) * 16 + k3_h2 + t + 4],
                z2_0, z2_1, z2_2, z2_3);
            mma_m16n8k16_f16_f32(
                z3_0, z3_1, z3_2, z3_3, a3_0, a3_1, a3_2, a3_3,
                w->pw3_w_h2[(24 + g) * 16 + k3_h2 + t], w->pw3_w_h2[(24 + g) * 16 + k3_h2 + t + 4],
                z3_0, z3_1, z3_2, z3_3);
        }

        s_b.qlogits[r0][2 * t]          = quantize_kpcn2_logit(z0_0);
        s_b.qlogits[r0][2 * t + 1]      = quantize_kpcn2_logit(z0_1);
        s_b.qlogits[r1][2 * t]          = quantize_kpcn2_logit(z0_2);
        s_b.qlogits[r1][2 * t + 1]      = quantize_kpcn2_logit(z0_3);
        s_b.qlogits[r0][8 + 2 * t]      = quantize_kpcn2_logit(z1_0);
        s_b.qlogits[r0][8 + 2 * t + 1]  = quantize_kpcn2_logit(z1_1);
        s_b.qlogits[r1][8 + 2 * t]      = quantize_kpcn2_logit(z1_2);
        s_b.qlogits[r1][8 + 2 * t + 1]  = quantize_kpcn2_logit(z1_3);
        s_b.qlogits[r0][16 + 2 * t]     = quantize_kpcn2_logit(z2_0);
        s_b.qlogits[r0][16 + 2 * t + 1] = quantize_kpcn2_logit(z2_1);
        s_b.qlogits[r1][16 + 2 * t]     = quantize_kpcn2_logit(z2_2);
        s_b.qlogits[r1][16 + 2 * t + 1] = quantize_kpcn2_logit(z2_3);
        s_b.qlogits[r0][24 + 2 * t]     = quantize_kpcn2_logit(z3_0);
        s_b.qlogits[r0][24 + 2 * t + 1] = quantize_kpcn2_logit(z3_1);
        s_b.qlogits[r1][24 + 2 * t]     = quantize_kpcn2_logit(z3_2);
        s_b.qlogits[r1][24 + 2 * t + 1] = quantize_kpcn2_logit(z3_3);
    }
    __syncthreads();

    // ---- Phase 5: Coalesced 9-plane SoA uint32 stores (3 planes/scale = 12 B/px/scale) ----
    if (out_active && p.logits_soa != nullptr) {
        const std::size_t sw = static_cast<std::size_t>(p.w);
        const std::size_t np = sw * static_cast<std::size_t>(p.h);
        const std::size_t out_idx = static_cast<std::size_t>(out_y) * sw +
                                    static_cast<std::size_t>(out_x);
        uint4 v0, v1;
        std::memcpy(&v0, &s_b.qlogits[tid][0], sizeof(uint4));
        std::memcpy(&v1, &s_b.qlogits[tid][16], sizeof(uint4));
        const std::uint32_t beta_nz = v1.w & 0xffff0000u;
        std::uint32_t* dst = p.logits_soa + out_idx;
        *dst = v0.x;                            dst += np;
        *dst = v0.y;                            dst += np;
        *dst = (v0.z & 0x0000ffffu) | beta_nz;  dst += np;
        *dst = (v0.z >> 16) | (v0.w << 16);     dst += np;
        *dst = (v0.w >> 16) | (v1.x << 16);     dst += np;
        *dst = (v1.x >> 16) | beta_nz;          dst += np;
        *dst = v1.y;                            dst += np;
        *dst = v1.z;                            dst += np;
        *dst = v1.w;
    }
}

// KPCN2 Kernel 2: Dilated 3x3 Non-Separable Bilateral Apply (Step=1,2,4; <= 64r, 0/0 spill).
template<bool UseFp16 = false, int Step = 1, bool WriteHist = false, bool FuseRemod = false>
__global__ ACG_LAUNCH_BOUNDS(128, 8)
void cuda_kpcn2_apply_kernel(const ACG_GRID_CONSTANT Kpcn2Params p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
        static_cast<int>(threadIdx.x), x, y);
    if (x < p.w && y < p.h) {
        kpcn2_apply_pixel<UseFp16, Step, WriteHist, FuseRemod, true>(x, y, p);
    }
}

#endif // __CUDACC__

// ---- Host / ACG_CUDA_EMU KPCN2 reference & 32-lane MMA tile emulator ----

template<bool UseFp16 = false>
inline void kpcn2_pred_cpu_ref(
    const Kpcn2Params& p,
    const KpcnV2Weights& weights,
    bool simulate_fp16 = false) {
    if (p.w <= 0 || p.h <= 0 || !p.gbuf || (!p.logits_soa && !p.logits)) return;
    const int w = p.w, h = p.h;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);

    auto q16 = [simulate_fp16](float v) noexcept -> float {
        return simulate_fp16 ? fp16_to_float(float_to_fp16_rn(v)) : v;
    };

    std::vector<float> feat(n * kInChannels, 0.f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * w + x;
            float* f = feat.data() + idx * kInChannels;
            extract_kpcn2_features<UseFp16>(p, x, y, f);
            if (simulate_fp16) {
                for (int c = 0; c < kInChannels; ++c) f[c] = q16(f[c]);
            }
        }
    }

    std::vector<float> h1(n * kHidChannels, 0.f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float dw[kInChannels]{};
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = kpcn_clamp_i(y + dy, 0, h - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = kpcn_clamp_i(x + dx, 0, w - 1);
                    const int k = (dy + 1) * 3 + (dx + 1);
                    const float* f = feat.data() + (static_cast<std::size_t>(ny) * w + nx) * kInChannels;
                    for (int c = 0; c < kInChannels; ++c) dw[c] += f[c] * weights.dw1_w[c * 9 + k];
                }
            }
            for (int c = 0; c < kInChannels; ++c) dw[c] = q16(dw[c]);
            float* dst = h1.data() + (static_cast<std::size_t>(y) * w + x) * kHidChannels;
            for (int o = 0; o < kHidChannels; ++o) {
                float acc = weights.pw1_b[o];
                for (int c = 0; c < kInChannels; ++c) acc += dw[c] * q16(weights.pw1_w[o * kInChannels + c]);
                dst[o] = q16(acc > 0.f ? acc : 0.f);
            }
        }
    }

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * w + x;
            if (!is_kpcn_active(p.gbuf[idx])) continue;

            float dw[kHidChannels]{};
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = kpcn_clamp_i(y + dy, 0, h - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = kpcn_clamp_i(x + dx, 0, w - 1);
                    const int k = (dy + 1) * 3 + (dx + 1);
                    const float* s = h1.data() + (static_cast<std::size_t>(ny) * w + nx) * kHidChannels;
                    for (int c = 0; c < kHidChannels; ++c) dw[c] += s[c] * weights.dw2_w[c * 9 + k];
                }
            }
            for (int c = 0; c < kHidChannels; ++c) dw[c] = q16(dw[c]);

            const float* skip = h1.data() + idx * kHidChannels;
            float h2[kHidChannels]{};
            for (int o = 0; o < kHidChannels; ++o) {
                float acc = weights.pw2_b[o] + skip[o];
                for (int c = 0; c < kHidChannels; ++c) acc += dw[c] * q16(weights.pw2_w[o * kHidChannels + c]);
                h2[o] = q16(acc > 0.f ? acc : 0.f);
            }

            std::int8_t qpix[kV2OutChannels];
            for (int o = 0; o < kV2OutChannels; ++o) {
                float acc = weights.pw3_b[o];
                for (int c = 0; c < kHidChannels; ++c) acc += h2[c] * q16(weights.pw3_w[o * kHidChannels + c]);
                qpix[o] = quantize_kpcn2_logit(acc);
            }
            if (p.logits_soa != nullptr) {
                store_kpcn2_logits_soa_pixel(p.logits_soa, n, idx, qpix);
            }
            if (p.logits != nullptr) {
                std::memcpy(p.logits[idx].v, qpix, sizeof(qpix));
            }
        }
    }
}

template<bool UseFp16 = false>
inline void kpcn2_pred_tile_mma_emu(
    const Kpcn2Params& p,
    const KpcnV2Weights& weights) {
    if (p.w <= 0 || p.h <= 0 || !p.gbuf || (!p.logits_soa && !p.logits)) return;
    const int w = p.w, h = p.h;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    const KpcnV2DeviceWeights dw = weights.to_device_weights();
    const int gx_tiles = (w + kTileW - 1) / kTileW;
    const int gy_tiles = (h + kTileH - 1) / kTileH;

    for (int by = 0; by < gy_tiles; ++by) {
        for (int bx = 0; bx < gx_tiles; ++bx) {
            const int tile_x0 = bx * kTileW;
            const int tile_y0 = by * kTileH;
            bool any_active = false;
            for (int ly = 0; ly < kTileH && !any_active; ++ly) {
                for (int lx = 0; lx < kTileW; ++lx) {
                    const int ox = tile_x0 + lx, oy = tile_y0 + ly;
                    if (ox < w && oy < h && is_kpcn_active(p.gbuf[static_cast<std::size_t>(oy) * w + ox])) {
                        any_active = true;
                        break;
                    }
                }
            }
            if (!any_active) continue;

            std::uint32_t s_in[kInPx][8]{};
            std::uint32_t s_dw1[kL1Pad][8]{};
            std::uint32_t s_h1[kL1Pad][16]{};
            std::uint32_t s_dw2[kOutPx][16]{};
            std::int8_t s_qlogits[kOutPx][kV2OutChannels]{};

            // Phase 1
            for (int idx = 0; idx < kInPx; ++idx) {
                const int iy = idx / kInW;
                const int ix = idx - iy * kInW;
                const int gx = kpcn_clamp_i(tile_x0 + ix - 2, 0, w - 1);
                const int gy = kpcn_clamp_i(tile_y0 + iy - 2, 0, h - 1);
                float feat[kInChannels];
                extract_kpcn2_features<UseFp16>(p, gx, gy, feat);
                for (int cp = 0; cp < 8; ++cp) {
                    s_in[idx][cp] = pack_f32x2_to_h2_bits(feat[2 * cp], feat[2 * cp + 1]);
                }
            }
            // Phase 2A
            for (int idx = 0; idx < kL1Px; ++idx) {
                const int l1_y = idx / kL1W;
                const int l1_x = idx - l1_y * kL1W;
                const int raw_gx = tile_x0 + l1_x - 1;
                const int raw_gy = tile_y0 + l1_y - 1;
                const int cx = l1_x + (kpcn_clamp_i(raw_gx, 0, w - 1) - raw_gx) + 1;
                const int cy = l1_y + (kpcn_clamp_i(raw_gy, 0, h - 1) - raw_gy) + 1;
                for (int cp = 0; cp < 8; ++cp) {
                    float acc0 = 0.f, acc1 = 0.f;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int k = (dy + 1) * 3 + (dx + 1);
                            float f0, f1;
                            unpack_h2_to_f32x2(s_in[(cy + dy) * kInW + (cx + dx)][cp], f0, f1);
                            acc0 += f0 * dw.dw1_w[(2 * cp) * 9 + k];
                            acc1 += f1 * dw.dw1_w[(2 * cp + 1) * 9 + k];
                        }
                    }
                    s_dw1[idx][swiz16(idx, cp)] = pack_f32x2_to_h2_bits(acc0, acc1);
                }
            }
            // Phase 2B
            for (int m_tile = 0; m_tile < 12; ++m_tile) {
                const int m_base = m_tile * 16;
                std::uint32_t a[32][4]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, t = lane & 3;
                    const int r0 = m_base + g, r1 = m_base + g + 8;
                    a[lane][0] = s_dw1[r0][swiz16(r0, t)];
                    a[lane][1] = s_dw1[r1][swiz16(r1, t)];
                    a[lane][2] = s_dw1[r0][swiz16(r0, t + 4)];
                    a[lane][3] = s_dw1[r1][swiz16(r1, t + 4)];
                }
                for (int n_blk = 0; n_blk < 4; ++n_blk) {
                    const int n_base = n_blk * 8;
                    std::uint32_t b[32][2]{};
                    float c[32][4]{}, d[32][4]{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2, t = lane & 3;
                        const int w_row = n_base + g;
                        b[lane][0] = dw.pw1_w_h2[w_row * 8 + t];
                        b[lane][1] = dw.pw1_w_h2[w_row * 8 + t + 4];
                        c[lane][0] = c[lane][2] = dw.pw1_b[n_base + 2 * t];
                        c[lane][1] = c[lane][3] = dw.pw1_b[n_base + 2 * t + 1];
                    }
                    mma_m16n8k16_f16_f32_warp_emu(d, a, b, c);
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2, t = lane & 3;
                        const int r0 = m_base + g, r1 = m_base + g + 8;
                        const int col_h2 = n_blk * 4 + t;
                        s_h1[r0][swiz32(r0, col_h2)] = pack_f32x2_to_h2_bits(
                            d[lane][0] > 0.f ? d[lane][0] : 0.f,
                            d[lane][1] > 0.f ? d[lane][1] : 0.f);
                        s_h1[r1][swiz32(r1, col_h2)] = pack_f32x2_to_h2_bits(
                            d[lane][2] > 0.f ? d[lane][2] : 0.f,
                            d[lane][3] > 0.f ? d[lane][3] : 0.f);
                    }
                }
            }
            // Phase 3
            for (int tid = 0; tid < kOutPx; ++tid) {
                const int cx = (tid & 15) + 1;
                const int cy = (tid >> 4) + 1;
                for (int cp = 0; cp < 16; ++cp) {
                    float acc0 = 0.f, acc1 = 0.f;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int k = (dy + 1) * 3 + (dx + 1);
                            const int h1_row = (cy + dy) * kL1W + (cx + dx);
                            float f0, f1;
                            unpack_h2_to_f32x2(s_h1[h1_row][swiz32(h1_row, cp)], f0, f1);
                            acc0 += f0 * dw.dw2_w[(2 * cp) * 9 + k];
                            acc1 += f1 * dw.dw2_w[(2 * cp + 1) * 9 + k];
                        }
                    }
                    s_dw2[tid][swiz32(tid, cp)] = pack_f32x2_to_h2_bits(acc0, acc1);
                }
            }
            // Phase 4
            for (int m_tile = 0; m_tile < 8; ++m_tile) {
                const int m_base = m_tile * 16;
                std::uint32_t a2_0[32][4]{}, a2_1[32][4]{};
                float z0[32][4]{}, z1[32][4]{}, z2[32][4]{}, z3[32][4]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, t = lane & 3;
                    const int r0 = m_base + g, r1 = m_base + g + 8;
                    a2_0[lane][0] = s_dw2[r0][swiz32(r0, t)];
                    a2_0[lane][1] = s_dw2[r1][swiz32(r1, t)];
                    a2_0[lane][2] = s_dw2[r0][swiz32(r0, t + 4)];
                    a2_0[lane][3] = s_dw2[r1][swiz32(r1, t + 4)];
                    a2_1[lane][0] = s_dw2[r0][swiz32(r0, t + 8)];
                    a2_1[lane][1] = s_dw2[r1][swiz32(r1, t + 8)];
                    a2_1[lane][2] = s_dw2[r0][swiz32(r0, t + 12)];
                    a2_1[lane][3] = s_dw2[r1][swiz32(r1, t + 12)];
                    z0[lane][0] = z0[lane][2] = dw.pw3_b[2 * t];
                    z0[lane][1] = z0[lane][3] = dw.pw3_b[2 * t + 1];
                    z1[lane][0] = z1[lane][2] = dw.pw3_b[8 + 2 * t];
                    z1[lane][1] = z1[lane][3] = dw.pw3_b[8 + 2 * t + 1];
                    z2[lane][0] = z2[lane][2] = dw.pw3_b[16 + 2 * t];
                    z2[lane][1] = z2[lane][3] = dw.pw3_b[16 + 2 * t + 1];
                    z3[lane][0] = z3[lane][2] = dw.pw3_b[24 + 2 * t];
                    z3[lane][1] = z3[lane][3] = dw.pw3_b[24 + 2 * t + 1];
                }
                for (int k3_blk = 0; k3_blk < 2; ++k3_blk) {
                    std::uint32_t a3[32][4]{};
                    for (int sub = 0; sub < 2; ++sub) {
                        const int n_blk = 2 * k3_blk + sub;
                        const int n_base = n_blk * 8;
                        float d[32][4]{};
                        std::uint32_t b0[32][2]{}, b1[32][2]{};
                        for (int lane = 0; lane < 32; ++lane) {
                            const int g = lane >> 2, t = lane & 3;
                            const int r0 = m_base + g, r1 = m_base + g + 8;
                            const int h1_r0 = ((r0 >> 4) + 1) * kL1W + ((r0 & 15) + 1);
                            const int h1_r1 = ((r1 >> 4) + 1) * kL1W + ((r1 & 15) + 1);
                            float s0_lo, s0_hi, s1_lo, s1_hi;
                            unpack_h2_to_f32x2(s_h1[h1_r0][swiz32(h1_r0, n_blk * 4 + t)], s0_lo, s0_hi);
                            unpack_h2_to_f32x2(s_h1[h1_r1][swiz32(h1_r1, n_blk * 4 + t)], s1_lo, s1_hi);
                            d[lane][0] = dw.pw2_b[n_base + 2 * t] + s0_lo;
                            d[lane][1] = dw.pw2_b[n_base + 2 * t + 1] + s0_hi;
                            d[lane][2] = dw.pw2_b[n_base + 2 * t] + s1_lo;
                            d[lane][3] = dw.pw2_b[n_base + 2 * t + 1] + s1_hi;
                            const int w_row = n_base + g;
                            b0[lane][0] = dw.pw2_w_h2[w_row * 16 + t];
                            b0[lane][1] = dw.pw2_w_h2[w_row * 16 + t + 4];
                            b1[lane][0] = dw.pw2_w_h2[w_row * 16 + 8 + t];
                            b1[lane][1] = dw.pw2_w_h2[w_row * 16 + 12 + t];
                        }
                        mma_m16n8k16_f16_f32_warp_emu(d, a2_0, b0, d);
                        mma_m16n8k16_f16_f32_warp_emu(d, a2_1, b1, d);
                        for (int lane = 0; lane < 32; ++lane) {
                            a3[lane][2 * sub] = pack_f32x2_to_h2_bits(
                                d[lane][0] > 0.f ? d[lane][0] : 0.f,
                                d[lane][1] > 0.f ? d[lane][1] : 0.f);
                            a3[lane][2 * sub + 1] = pack_f32x2_to_h2_bits(
                                d[lane][2] > 0.f ? d[lane][2] : 0.f,
                                d[lane][3] > 0.f ? d[lane][3] : 0.f);
                        }
                    }
                    std::uint32_t b3_0[32][2]{}, b3_1[32][2]{}, b3_2[32][2]{}, b3_3[32][2]{};
                    const int k3_h2 = k3_blk * 8;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2, t = lane & 3;
                        b3_0[lane][0] = dw.pw3_w_h2[g * 16 + k3_h2 + t];
                        b3_0[lane][1] = dw.pw3_w_h2[g * 16 + k3_h2 + t + 4];
                        b3_1[lane][0] = dw.pw3_w_h2[(8 + g) * 16 + k3_h2 + t];
                        b3_1[lane][1] = dw.pw3_w_h2[(8 + g) * 16 + k3_h2 + t + 4];
                        b3_2[lane][0] = dw.pw3_w_h2[(16 + g) * 16 + k3_h2 + t];
                        b3_2[lane][1] = dw.pw3_w_h2[(16 + g) * 16 + k3_h2 + t + 4];
                        b3_3[lane][0] = dw.pw3_w_h2[(24 + g) * 16 + k3_h2 + t];
                        b3_3[lane][1] = dw.pw3_w_h2[(24 + g) * 16 + k3_h2 + t + 4];
                    }
                    mma_m16n8k16_f16_f32_warp_emu(z0, a3, b3_0, z0);
                    mma_m16n8k16_f16_f32_warp_emu(z1, a3, b3_1, z1);
                    mma_m16n8k16_f16_f32_warp_emu(z2, a3, b3_2, z2);
                    mma_m16n8k16_f16_f32_warp_emu(z3, a3, b3_3, z3);
                }
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, t = lane & 3;
                    const int r0 = m_base + g, r1 = m_base + g + 8;
                    s_qlogits[r0][2 * t]          = quantize_kpcn2_logit(z0[lane][0]);
                    s_qlogits[r0][2 * t + 1]      = quantize_kpcn2_logit(z0[lane][1]);
                    s_qlogits[r1][2 * t]          = quantize_kpcn2_logit(z0[lane][2]);
                    s_qlogits[r1][2 * t + 1]      = quantize_kpcn2_logit(z0[lane][3]);
                    s_qlogits[r0][8 + 2 * t]      = quantize_kpcn2_logit(z1[lane][0]);
                    s_qlogits[r0][8 + 2 * t + 1]  = quantize_kpcn2_logit(z1[lane][1]);
                    s_qlogits[r1][8 + 2 * t]      = quantize_kpcn2_logit(z1[lane][2]);
                    s_qlogits[r1][8 + 2 * t + 1]  = quantize_kpcn2_logit(z1[lane][3]);
                    s_qlogits[r0][16 + 2 * t]     = quantize_kpcn2_logit(z2[lane][0]);
                    s_qlogits[r0][16 + 2 * t + 1] = quantize_kpcn2_logit(z2[lane][1]);
                    s_qlogits[r1][16 + 2 * t]     = quantize_kpcn2_logit(z2[lane][2]);
                    s_qlogits[r1][16 + 2 * t + 1] = quantize_kpcn2_logit(z2[lane][3]);
                    s_qlogits[r0][24 + 2 * t]     = quantize_kpcn2_logit(z3[lane][0]);
                    s_qlogits[r0][24 + 2 * t + 1] = quantize_kpcn2_logit(z3[lane][1]);
                    s_qlogits[r1][24 + 2 * t]     = quantize_kpcn2_logit(z3[lane][2]);
                    s_qlogits[r1][24 + 2 * t + 1] = quantize_kpcn2_logit(z3[lane][3]);
                }
            }
            // Phase 5
            for (int tid = 0; tid < kOutPx; ++tid) {
                const int ox = tile_x0 + (tid & 15);
                const int oy = tile_y0 + (tid >> 4);
                if (ox >= w || oy >= h) continue;
                const std::size_t out_idx = static_cast<std::size_t>(oy) * w + ox;
                if (!is_kpcn_active(p.gbuf[out_idx])) continue;
                if (p.logits_soa != nullptr) {
                    store_kpcn2_logits_soa_pixel(p.logits_soa, n, out_idx, s_qlogits[tid]);
                }
                if (p.logits != nullptr) {
                    std::memcpy(p.logits[out_idx].v, s_qlogits[tid], sizeof(Kpcn2Logits));
                }
            }
        }
    }
}

namespace detail {

template<bool UseFp16>
inline void apply_kpcn2_cpu_impl(
    const acg_svgf_cuda::CudaSvgfParams& sp,
    const KpcnV2Weights& weights,
    bool fuse_remod,
    bool use_mma_emu,
    Kpcn2Logits* out_logits,
    std::uint8_t guard_flags = 0u,
    std::uint8_t is_s1_canon = 0u) {
    if (sp.w <= 0 || sp.h <= 0 || !sp.gbuf || !sp.src_col) return;
    const std::size_t n = static_cast<std::size_t>(sp.w) * static_cast<std::size_t>(sp.h);

    std::vector<std::uint32_t> local_logits_soa(static_cast<std::size_t>(kV2LogitSoaPlanes) * n, 0u);

    std::vector<acg_svgf_cuda::GpuWorkingColor<UseFp16>> local_pong_col;
    void* pong_col = sp.dst_col;
    if (pong_col == nullptr) {
        local_pong_col.resize(n);
        pong_col = local_pong_col.data();
    }

    std::vector<float> local_pong_var;
    float* pong_var = sp.dst_var;
    if (pong_var == nullptr && sp.src_var != nullptr) {
        local_pong_var.assign(n, 0.f);
        pong_var = local_pong_var.data();
    }

    Kpcn2Params p1 = make_kpcn2_params(
        sp, nullptr, nullptr, guard_flags, is_s1_canon, local_logits_soa.data());
    p1.dst_col = pong_col;
    p1.dst_var = pong_var;

    // 1. Predict 32 int8 logits per active pixel into 9-plane SoA layout.
    if (use_mma_emu) {
        kpcn2_pred_tile_mma_emu<UseFp16>(p1, weights);
    } else {
        kpcn2_pred_cpu_ref<UseFp16>(p1, weights, true);
    }
    if (out_logits != nullptr) {
        for (std::size_t idx = 0; idx < n; ++idx) {
            if (is_kpcn_active(sp.gbuf[idx])) {
                unpack_kpcn2_logits_soa_pixel(local_logits_soa.data(), n, idx, out_logits[idx]);
            }
        }
    }

    // 2. Scale 0 (step=1, WriteHist=true): ping -> pong + L0 next_hist writeback.
    for (int y = 0; y < sp.h; ++y) {
        for (int x = 0; x < sp.w; ++x) {
            kpcn2_apply_pixel<UseFp16, 1, true, false>(x, y, p1);
        }
    }

    // 3. Scale 1 (step=2, WriteHist=false): pong -> ping.
    Kpcn2Params p2 = p1;
    p2.src_col = pong_col;
    p2.dst_col = sp.src_col;
    p2.src_var = pong_var;
    p2.dst_var = sp.src_var;
    for (int y = 0; y < sp.h; ++y) {
        for (int x = 0; x < sp.w; ++x) {
            kpcn2_apply_pixel<UseFp16, 2, false, false>(x, y, p2);
        }
    }

    // 4. Scale 2 (step=4, WriteHist=false): ping -> remodulated output (or pong -> copy back to ping).
    Kpcn2Params p3 = p1;
    if (fuse_remod) {
        for (int y = 0; y < sp.h; ++y) {
            for (int x = 0; x < sp.w; ++x) {
                kpcn2_apply_pixel<UseFp16, 4, false, true>(x, y, p3);
            }
        }
    } else {
        for (int y = 0; y < sp.h; ++y) {
            for (int x = 0; x < sp.w; ++x) {
                kpcn2_apply_pixel<UseFp16, 4, false, false>(x, y, p3);
            }
        }
        std::memcpy(sp.src_col, pong_col, n * sizeof(acg_svgf_cuda::GpuWorkingColor<UseFp16>));
        if (sp.src_var != nullptr && pong_var != nullptr) {
            std::memcpy(sp.src_var, pong_var, n * sizeof(float));
        }
    }
}

} // namespace detail

// Complete Host/EMU KPCN2 reference runner for unit tests and ACG_CUDA_EMU validation.
inline void apply_kpcn2_cpu(
    const acg_svgf_cuda::CudaSvgfParams& sp,
    const KpcnV2Weights& weights,
    bool is_fp16 = false,
    bool fuse_remod = true,
    bool use_mma_emu = false,
    Kpcn2Logits* out_logits = nullptr,
    std::uint8_t guard_flags = 0u,
    std::uint8_t is_s1_canon = 0u) {
    if (is_fp16) {
        detail::apply_kpcn2_cpu_impl<true>(
            sp, weights, fuse_remod, use_mma_emu, out_logits, guard_flags, is_s1_canon);
    } else {
        detail::apply_kpcn2_cpu_impl<false>(
            sp, weights, fuse_remod, use_mma_emu, out_logits, guard_flags, is_s1_canon);
    }
}

// ---- GPU-resident (or CPU-backed) Temporal KPCN State ----

#ifdef __CUDACC__

class CudaKpcnState {
public:
    CudaKpcnState() {
        init_default_weights(h_weights_);
        init_kpcn2_trained_default_weights(h_v2_weights_);
    }
    ~CudaKpcnState() { release(); }

    CudaKpcnState(const CudaKpcnState&) = delete;
    CudaKpcnState& operator=(const CudaKpcnState&) = delete;

    void release() noexcept {
        free_ptr(d_prev_kpcn_);
        free_ptr(d_next_kpcn_);
        free_ptr(d_prev_mesh_id_);
        free_ptr(d_next_mesh_id_);
        free_ptr(d_tmp_h_);
        free_ptr(d_vert_weights_);
        free_ptr(d_weights_);
        free_ptr(d_kpcn2_logits_);
        free_ptr(d_v2_weights_);
        w_ = 0;
        h_ = 0;
        n_ = 0;
        v2_n_ = 0;
        has_prev_ = false;
        weights_uploaded_ = false;
        v2_weights_uploaded_ = false;
        v2_l1_configured_ = false;
    }

    void reset(int w, int h, cudaStream_t stream = 0) {
        release();
        if (w <= 0 || h <= 0) return;
        const int gy = (h + kTileH - 1) / kTileH;
        if (gy > acg_launch::kMaxGridDimY) {
            throw std::length_error("CudaKpcnState height exceeds CUDA 2D grid limit");
        }
        w_ = w;
        h_ = h;
        n_ = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        try {
            alloc_buf(d_prev_kpcn_, n_);
            alloc_buf(d_next_kpcn_, n_);
            alloc_buf(d_prev_mesh_id_, n_);
            alloc_buf(d_next_mesh_id_, n_);
            alloc_buf(d_tmp_h_, n_);
            alloc_buf(d_vert_weights_, n_);
            alloc_buf(d_weights_, 1u);
            cuda_check(cudaMemsetAsync(d_prev_kpcn_, 0, n_ * sizeof(acg_svgf::AtrousColor), stream),
                       "cudaMemset(kpcn_prev)");
            cuda_check(cudaMemsetAsync(d_prev_mesh_id_, 0xff, n_ * sizeof(std::int16_t), stream),
                       "cudaMemset(kpcn_prev_mesh_id)");
            upload_weights(h_weights_, stream);
        } catch (...) {
            release();
            throw;
        }
        has_prev_ = false;
    }

    void reset_history() noexcept { has_prev_ = false; }

    void upload_weights(const KpcnWeights& weights, cudaStream_t stream = 0) {
        h_weights_ = weights;
        if (!d_weights_) return;
        const KpcnDeviceWeights dw = h_weights_.to_device_weights();
        cuda_check(cudaMemcpyAsync(d_weights_, &dw, sizeof(KpcnDeviceWeights),
                                   cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync(kpcn_weights)");
        // Ensure host stack temporary dw has been copied before returning.
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(kpcn_weights)");
        weights_uploaded_ = true;
    }

    bool load_weights(const char* path, std::string* err = nullptr, cudaStream_t stream = 0) {
        KpcnWeights loaded{};
        if (!load_weights_file(path, loaded, err)) return false;
        loaded_from_file_ = true;
        upload_weights(loaded, stream);
        return true;
    }

    bool load_weights_from_env(const char* env_name = "ACG_KPCN_WEIGHTS",
                               std::string* err = nullptr, cudaStream_t stream = 0) {
        KpcnWeights loaded{};
        bool from_file = false;
        const bool ok = load_weights_from_env_or_default(loaded, env_name, &from_file, err);
        loaded_from_file_ = from_file;
        upload_weights(loaded, stream);
        return ok;
    }

    void upload_v2_weights(const KpcnV2Weights& weights, cudaStream_t stream = 0) {
        h_v2_weights_ = weights;
        if (!d_v2_weights_) alloc_buf(d_v2_weights_, 1u);
        const KpcnV2DeviceWeights dw = h_v2_weights_.to_device_weights();
        cuda_check(cudaMemcpyAsync(d_v2_weights_, &dw, sizeof(KpcnV2DeviceWeights),
                                   cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync(kpcn2_weights)");
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(kpcn2_weights)");
        v2_weights_uploaded_ = true;
    }

    bool load_v2_weights(const char* path, std::string* err = nullptr, cudaStream_t stream = 0) {
        KpcnV2Weights loaded{};
        if (!load_v2_weights_file(path, loaded, err)) return false;
        v2_loaded_from_file_ = true;
        upload_v2_weights(loaded, stream);
        return true;
    }

    bool load_v2_weights_from_env(const char* env_name = "ACG_KPCN_WEIGHTS",
                                  std::string* err = nullptr, cudaStream_t stream = 0) {
        KpcnV2Weights loaded{};
        bool from_file = false;
        const bool ok = load_v2_weights_from_env_or_default(loaded, env_name, &from_file, err);
        v2_loaded_from_file_ = from_file;
        if (ok) {
            upload_v2_weights(loaded, stream);
        } else {
            h_v2_weights_ = loaded;
            v2_weights_uploaded_ = false;
        }
        return ok;
    }

    void process(const KpcnFrameInputs& in, cudaStream_t stream = 0) {
        if (w_ <= 0 || h_ <= 0 || !in.gbuf) return;
        if (!weights_uploaded_) upload_weights(h_weights_, stream);

        const KpcnParams p = make_kpcn_params(
            w_, h_, in, has_prev_,
            d_prev_kpcn_, d_prev_mesh_id_,
            d_next_kpcn_, d_next_mesh_id_,
            d_tmp_h_, d_vert_weights_, d_weights_);

        const dim3 block(128u, 1u, 1u);
        const dim3 grid(static_cast<unsigned>((w_ + kTileW - 1) / kTileW),
                        static_cast<unsigned>((h_ + kTileH - 1) / kTileH), 1u);

        kpcn_sm90_predict_apply_h_kernel<<<grid, block, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "kpcn_sm90_predict_apply_h_kernel");

        kpcn_sm90_apply_v_remod_kernel<<<grid, block, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "kpcn_sm90_apply_v_remod_kernel");

        std::swap(d_prev_kpcn_, d_next_kpcn_);
        std::swap(d_prev_mesh_id_, d_next_mesh_id_);
        has_prev_ = true;
    }

    void process_v2(const acg_svgf_cuda::CudaSvgfParams& sp, bool is_fp16,
                    bool fuse_remod, cudaStream_t stream = 0,
                    std::uint8_t guard_flags = 0u, std::uint8_t is_s1_canon = 0u) {
        if (sp.w <= 0 || sp.h <= 0 || !sp.gbuf || !sp.src_col || !sp.dst_col) return;
        ensure_v2_logits(sp.w, sp.h);
        if (!v2_weights_uploaded_ || !d_v2_weights_) upload_v2_weights(h_v2_weights_, stream);

        if (is_fp16) {
            process_v2_impl<true>(sp, fuse_remod, stream, guard_flags, is_s1_canon);
        } else {
            process_v2_impl<false>(sp, fuse_remod, stream, guard_flags, is_s1_canon);
        }
    }

    int width() const noexcept { return w_; }
    int height() const noexcept { return h_; }
    bool has_prev() const noexcept { return has_prev_; }
    bool weights_loaded_from_file() const noexcept { return loaded_from_file_; }
    bool v2_weights_loaded_from_file() const noexcept { return v2_loaded_from_file_; }
    const KpcnWeights& host_weights() const noexcept { return h_weights_; }
    const KpcnV2Weights& host_v2_weights() const noexcept { return h_v2_weights_; }
    const acg_svgf::AtrousColor* prev_output() const noexcept { return has_prev_ ? d_prev_kpcn_ : nullptr; }

private:
    static void cuda_check(cudaError_t err, const char* what) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
        }
    }
    template<typename T>
    static void alloc_buf(T*& ptr, std::size_t count) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)), "cudaMalloc(kpcn)");
    }
    template<typename T>
    static void free_ptr(T*& ptr) noexcept {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }

    void configure_v2_l1_carveout() {
        if (v2_l1_configured_) return;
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
        set_l1(reinterpret_cast<const void*>(cuda_kpcn2_apply_kernel<false, 1, true, false>));
        set_l1(reinterpret_cast<const void*>(cuda_kpcn2_apply_kernel<false, 2, false, false>));
        set_l1(reinterpret_cast<const void*>(cuda_kpcn2_apply_kernel<false, 4, false, true>));
        set_l1(reinterpret_cast<const void*>(cuda_kpcn2_apply_kernel<false, 4, false, false>));
        set_l1(reinterpret_cast<const void*>(cuda_kpcn2_apply_kernel<true, 1, true, false>));
        set_l1(reinterpret_cast<const void*>(cuda_kpcn2_apply_kernel<true, 2, false, false>));
        set_l1(reinterpret_cast<const void*>(cuda_kpcn2_apply_kernel<true, 4, false, true>));
        set_l1(reinterpret_cast<const void*>(cuda_kpcn2_apply_kernel<true, 4, false, false>));
        v2_l1_configured_ = true;
    }

    void ensure_v2_logits(int w, int h) {
        configure_v2_l1_carveout();
        const std::size_t need = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        if (d_kpcn2_logits_ && v2_n_ >= need) {
            return;
        }
        const int gy = (h + kTileH - 1) / kTileH;
        if (gy > acg_launch::kMaxGridDimY) {
            throw std::length_error("CudaKpcnState KPCN2 height exceeds CUDA 2D grid limit");
        }
        free_ptr(d_kpcn2_logits_);
        alloc_buf(d_kpcn2_logits_, static_cast<std::size_t>(kV2LogitSoaPlanes) * need);
        v2_n_ = need;
    }

    template<bool UseFp16>
    void process_v2_impl(const acg_svgf_cuda::CudaSvgfParams& sp, bool fuse_remod, cudaStream_t stream,
                         std::uint8_t guard_flags, std::uint8_t is_s1_canon) {
        const dim3 block(128u, 1u, 1u);
        const dim3 grid(static_cast<unsigned>((sp.w + kTileW - 1) / kTileW),
                        static_cast<unsigned>((sp.h + kTileH - 1) / kTileH), 1u);

        Kpcn2Params p1 = make_kpcn2_params(
            sp, nullptr, d_v2_weights_, guard_flags, is_s1_canon, d_kpcn2_logits_);

        // Pass 1: Hopper sm_90 Tensor Core encoder -> 32 int8 logits/px in L2-resident buffer.
        cuda_kpcn2_pred_kernel<UseFp16><<<grid, block, 0, stream>>>(p1);
        cuda_check(cudaGetLastError(), "cuda_kpcn2_pred_kernel");

        // Pass 2 (Scale 0, step=1): ping -> pong + L0 !eff_static_safe next_hist writeback.
        cuda_kpcn2_apply_kernel<UseFp16, 1, true, false><<<grid, block, 0, stream>>>(p1);
        cuda_check(cudaGetLastError(), "cuda_kpcn2_apply_kernel<step=1>");

        // Pass 3 (Scale 1, step=2): pong -> ping.
        Kpcn2Params p2 = p1;
        p2.src_col = sp.dst_col;
        p2.dst_col = sp.src_col;
        p2.src_var = sp.dst_var;
        p2.dst_var = sp.src_var;
        cuda_kpcn2_apply_kernel<UseFp16, 2, false, false><<<grid, block, 0, stream>>>(p2);
        cuda_check(cudaGetLastError(), "cuda_kpcn2_apply_kernel<step=2>");

        // Pass 4 (Scale 2, step=4): ping -> fused remod+tonemap OR pong (+ D2D back to ping for post_fn).
        if (fuse_remod) {
            cuda_kpcn2_apply_kernel<UseFp16, 4, false, true><<<grid, block, 0, stream>>>(p1);
            cuda_check(cudaGetLastError(), "cuda_kpcn2_apply_kernel<step=4,remod>");
        } else {
            cuda_kpcn2_apply_kernel<UseFp16, 4, false, false><<<grid, block, 0, stream>>>(p1);
            cuda_check(cudaGetLastError(), "cuda_kpcn2_apply_kernel<step=4,no-remod>");
            const std::size_t np = static_cast<std::size_t>(sp.w) * static_cast<std::size_t>(sp.h);
            cuda_check(cudaMemcpyAsync(sp.src_col, sp.dst_col,
                                       np * sizeof(acg_svgf_cuda::GpuWorkingColor<UseFp16>),
                                       cudaMemcpyDeviceToDevice, stream),
                       "cudaMemcpyAsync(kpcn2_pong_to_ping_col)");
            if (sp.src_var != nullptr && sp.dst_var != nullptr) {
                cuda_check(cudaMemcpyAsync(sp.src_var, sp.dst_var, np * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream),
                           "cudaMemcpyAsync(kpcn2_pong_to_ping_var)");
            }
        }
    }

    int w_ = 0, h_ = 0;
    std::size_t n_ = 0;
    std::size_t v2_n_ = 0;
    bool has_prev_ = false;
    bool weights_uploaded_ = false;
    bool loaded_from_file_ = false;
    bool v2_weights_uploaded_ = false;
    bool v2_loaded_from_file_ = false;
    bool v2_l1_configured_ = false;
    KpcnWeights h_weights_{};
    KpcnV2Weights h_v2_weights_{};
    acg_svgf::AtrousColor* d_prev_kpcn_ = nullptr;
    acg_svgf::AtrousColor* d_next_kpcn_ = nullptr;
    std::int16_t* d_prev_mesh_id_ = nullptr;
    std::int16_t* d_next_mesh_id_ = nullptr;
    KpcnTmpH* d_tmp_h_ = nullptr;
    KpcnVertWeights* d_vert_weights_ = nullptr;
    KpcnDeviceWeights* d_weights_ = nullptr;
    std::uint32_t* d_kpcn2_logits_ = nullptr;
    KpcnV2DeviceWeights* d_v2_weights_ = nullptr;
};

#else // Host / ACG_CUDA_EMU state

class CudaKpcnState {
public:
    CudaKpcnState() {
        init_default_weights(h_weights_);
        init_kpcn2_trained_default_weights(h_v2_weights_);
    }

    void release() noexcept {
        prev_kpcn_.clear();
        next_kpcn_.clear();
        prev_mesh_id_.clear();
        next_mesh_id_.clear();
        w_ = 0;
        h_ = 0;
        has_prev_ = false;
    }

    void reset(int w, int h) {
        release();
        if (w <= 0 || h <= 0) return;
        w_ = w;
        h_ = h;
        const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        prev_kpcn_.assign(n, acg_svgf::AtrousColor{0.f, 0.f, 0.f, 0.f});
        next_kpcn_.assign(n, acg_svgf::AtrousColor{0.f, 0.f, 0.f, 0.f});
        prev_mesh_id_.assign(n, static_cast<std::int16_t>(-1));
        next_mesh_id_.assign(n, static_cast<std::int16_t>(-1));
        has_prev_ = false;
    }

    void reset_history() noexcept { has_prev_ = false; }

    void upload_weights(const KpcnWeights& weights) noexcept { h_weights_ = weights; }

    bool load_weights(const char* path, std::string* err = nullptr) {
        KpcnWeights loaded{};
        if (!load_weights_file(path, loaded, err)) return false;
        h_weights_ = loaded;
        loaded_from_file_ = true;
        return true;
    }

    bool load_weights_from_env(const char* env_name = "ACG_KPCN_WEIGHTS",
                               std::string* err = nullptr) {
        KpcnWeights loaded{};
        bool from_file = false;
        const bool ok = load_weights_from_env_or_default(loaded, env_name, &from_file, err);
        h_weights_ = loaded;
        loaded_from_file_ = from_file;
        return ok;
    }

    void upload_v2_weights(const KpcnV2Weights& weights) noexcept { h_v2_weights_ = weights; }

    bool load_v2_weights(const char* path, std::string* err = nullptr) {
        KpcnV2Weights loaded{};
        if (!load_v2_weights_file(path, loaded, err)) return false;
        h_v2_weights_ = loaded;
        v2_loaded_from_file_ = true;
        return true;
    }

    bool load_v2_weights_from_env(const char* env_name = "ACG_KPCN_WEIGHTS",
                                  std::string* err = nullptr) {
        KpcnV2Weights loaded{};
        bool from_file = false;
        const bool ok = load_v2_weights_from_env_or_default(loaded, env_name, &from_file, err);
        h_v2_weights_ = loaded;
        v2_loaded_from_file_ = from_file;
        return ok;
    }

    void process(const KpcnFrameInputs& in, bool use_mma_emu = false) {
        if (w_ <= 0 || h_ <= 0 || !in.gbuf) return;
        if (use_mma_emu) {
            kpcn_eval_tile_mma_emu(
                w_, h_, in, h_weights_, has_prev_,
                prev_kpcn_.data(), prev_mesh_id_.data(),
                next_kpcn_.data(), next_mesh_id_.data());
        } else {
            kpcn_eval_cpu_ref(
                w_, h_, in, h_weights_, has_prev_,
                prev_kpcn_.data(), prev_mesh_id_.data(),
                next_kpcn_.data(), next_mesh_id_.data());
        }
        prev_kpcn_.swap(next_kpcn_);
        prev_mesh_id_.swap(next_mesh_id_);
        has_prev_ = true;
    }

    void process_v2(const acg_svgf_cuda::CudaSvgfParams& sp, bool is_fp16,
                    bool fuse_remod, bool use_mma_emu = false,
                    std::uint8_t guard_flags = 0u, std::uint8_t is_s1_canon = 0u) {
        apply_kpcn2_cpu(sp, h_v2_weights_, is_fp16, fuse_remod, use_mma_emu, nullptr,
                        guard_flags, is_s1_canon);
    }

    int width() const noexcept { return w_; }
    int height() const noexcept { return h_; }
    bool has_prev() const noexcept { return has_prev_; }
    bool weights_loaded_from_file() const noexcept { return loaded_from_file_; }
    bool v2_weights_loaded_from_file() const noexcept { return v2_loaded_from_file_; }
    const KpcnWeights& host_weights() const noexcept { return h_weights_; }
    const KpcnV2Weights& host_v2_weights() const noexcept { return h_v2_weights_; }
    const acg_svgf::AtrousColor* prev_output() const noexcept {
        return has_prev_ ? prev_kpcn_.data() : nullptr;
    }

private:
    int w_ = 0, h_ = 0;
    bool has_prev_ = false;
    bool loaded_from_file_ = false;
    bool v2_loaded_from_file_ = false;
    KpcnWeights h_weights_{};
    KpcnV2Weights h_v2_weights_{};
    std::vector<acg_svgf::AtrousColor> prev_kpcn_;
    std::vector<acg_svgf::AtrousColor> next_kpcn_;
    std::vector<std::int16_t> prev_mesh_id_;
    std::vector<std::int16_t> next_mesh_id_;
};

#endif // __CUDACC__

} // namespace acg_kpcn

#endif // ACG_KPCN_SM90_CUH_INCLUDED

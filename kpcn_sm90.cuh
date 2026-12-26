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
    bool direct_timber_top_only = false;                  // matches CudaSvgfParams::direct_timber_top_only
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
    // Exclude glass, miss/background (< 0), balls (>= 100), and emissive EdgeLamp halo / Lamp (30, 31).
    return (gb.is_glass == 0u && gb.mesh_id >= 0 && gb.mesh_id < 30);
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
                                        p.direct_mid_mask, p.direct_timber_top_only != 0u)) {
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
                                        p.direct_mid_mask, p.direct_timber_top_only != 0u)) {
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
    p.direct_timber_top_only = in.direct_timber_top_only ? 1u : 0u;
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

// ---- GPU-resident (or CPU-backed) Temporal KPCN State ----

#ifdef __CUDACC__

class CudaKpcnState {
public:
    CudaKpcnState() { init_default_weights(h_weights_); }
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
        w_ = 0;
        h_ = 0;
        n_ = 0;
        has_prev_ = false;
        weights_uploaded_ = false;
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

    int width() const noexcept { return w_; }
    int height() const noexcept { return h_; }
    bool has_prev() const noexcept { return has_prev_; }
    bool weights_loaded_from_file() const noexcept { return loaded_from_file_; }
    const KpcnWeights& host_weights() const noexcept { return h_weights_; }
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

    int w_ = 0, h_ = 0;
    std::size_t n_ = 0;
    bool has_prev_ = false;
    bool weights_uploaded_ = false;
    bool loaded_from_file_ = false;
    KpcnWeights h_weights_{};
    acg_svgf::AtrousColor* d_prev_kpcn_ = nullptr;
    acg_svgf::AtrousColor* d_next_kpcn_ = nullptr;
    std::int16_t* d_prev_mesh_id_ = nullptr;
    std::int16_t* d_next_mesh_id_ = nullptr;
    KpcnTmpH* d_tmp_h_ = nullptr;
    KpcnVertWeights* d_vert_weights_ = nullptr;
    KpcnDeviceWeights* d_weights_ = nullptr;
};

#else // Host / ACG_CUDA_EMU state

class CudaKpcnState {
public:
    CudaKpcnState() { init_default_weights(h_weights_); }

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

    int width() const noexcept { return w_; }
    int height() const noexcept { return h_; }
    bool has_prev() const noexcept { return has_prev_; }
    bool weights_loaded_from_file() const noexcept { return loaded_from_file_; }
    const KpcnWeights& host_weights() const noexcept { return h_weights_; }
    const acg_svgf::AtrousColor* prev_output() const noexcept {
        return has_prev_ ? prev_kpcn_.data() : nullptr;
    }

private:
    int w_ = 0, h_ = 0;
    bool has_prev_ = false;
    bool loaded_from_file_ = false;
    KpcnWeights h_weights_{};
    std::vector<acg_svgf::AtrousColor> prev_kpcn_;
    std::vector<acg_svgf::AtrousColor> next_kpcn_;
    std::vector<std::int16_t> prev_mesh_id_;
    std::vector<std::int16_t> next_mesh_id_;
};

#endif // __CUDACC__

} // namespace acg_kpcn

#endif // ACG_KPCN_SM90_CUH_INCLUDED

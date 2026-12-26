#ifndef ACG_PRIMARY_SAMPLING_H
#define ACG_PRIMARY_SAMPLING_H

// Included in acg_scene_detail after hash32(). Each projection has its own
// digital shift; changing the path count never moves an existing sample.
struct FirstSample {
    uint32_t sample=~0u,key=0;
    bool sobol=false;
    uint8_t stbn=0;
    uint16_t px=0,py=0,frame=0;
};
static_assert(sizeof(FirstSample)==16,"FirstSample must stay 16 bytes for 2-register ARM64 ABI");

enum PrimaryDimension { RasterX, RasterY, EmitterX, EmitterZ, Lobe, DirectionU, DirectionV, PrimaryDimensions };
enum StbnChannel {
    StbnRasterX=RasterX,
    StbnRasterY=RasterY,
    StbnEmitterX=EmitterX,
    StbnEmitterZ=EmitterZ,
    StbnLobe=Lobe,
    StbnDirectionU=DirectionU,
    StbnDirectionV=DirectionV,
    StbnRR=PrimaryDimensions,
    StbnPtRR=PrimaryDimensions+1,
    StbnPrimaryChannels=PrimaryDimensions+2,
    StbnIndLightSel=StbnPrimaryChannels,
    StbnIndEmitterX=StbnPrimaryChannels+1,
    StbnIndEmitterZ=StbnPrimaryChannels+2,
    StbnIndRR=StbnPrimaryChannels+3,
    StbnIndDirU=StbnPrimaryChannels+4,
    StbnIndDirV=StbnPrimaryChannels+5,
    StbnIndLobe=StbnPrimaryChannels+6,
    StbnChannels=StbnPrimaryChannels+7
};

struct StbnParams {
    // Q-linearly independent irrational temporal steps (all odd mod 2^32),
    // disjoint from R2 (1/g, 1/g^2) used by first_light_r2/bounce_light_r2 sample progression.
    uint32_t frame_step[StbnChannels];
    uint8_t vac_ox[StbnChannels],vac_oy[StbnChannels];
};

static constexpr StbnParams stbn_params_host={
    {
        0x5be0c215u, // RasterX:     fract(sqrt(19))
        0x629a2023u, // RasterY:     fract(sqrt(29))
        0x9b05688du, // EmitterX:    fract(sqrt(13))
        0x9158a41du, // EmitterZ:    fract(sqrt(31))
        0x9e3779b9u, // Lobe:        1/phi (golden ratio)
        0x6a09e667u, // DirectionU:  fract(sqrt(2))
        0xbb67ae85u, // DirectionV:  fract(sqrt(3))
        0xa54ff53bu, // StbnRR:      fract(sqrt(7))
        0x510e527fu, // StbnPtRR:    fract(sqrt(11))
        0xd34f03cfu, // IndLightSel: fract(sqrt(521))
        0x9d3b47a9u, // IndEmitterX: fract(sqrt(877))
        0x6faa746fu, // IndEmitterZ: fract(sqrt(647))
        0xd94ebeb3u, // IndRR:       fract(sqrt(97))
        0x77c9c211u, // IndDirU:     fract(sqrt(379))
        0x71638d8bu, // IndDirV:     fract(sqrt(809))
        0xd06dcbcdu, // IndLobe:     fract(sqrt(719))
    },
    {0,1,11,20,0,9,11,30,3,28,1,24,1,10,22,25},
    {0,18,20,1,17,2,3,4,24,13,29,21,12,28,20,6},
};

struct StbnLut32 { uint8_t v[1024]; };
// Deterministic tileable 32x32 Void-and-Cluster blue-noise rank table (sigma=1.9, 4x per 0..255).
static constexpr StbnLut32 stbn_32x32_host={{
    120, 37, 89,137,  5,158,218, 79,170,154,240,205,100,222, 51, 73,181,111, 82, 17,174,195, 85,152,204, 26, 72,147,195,238,134, 66,
    234,198, 75,244,113, 67,250, 15, 34,117, 71, 11,172, 87,126,213, 25,240,203,227, 52,138, 34,237, 97, 59,123, 42,102, 85,  1,180,
     97, 53,225,149, 29,193,132,180,144,216, 47,133,246, 31,194,152, 94, 47,160,  5,118, 67,164, 13,215,170,248,183,159, 24,213,151,
     19,169, 12,102, 45,208, 88, 57,233, 94,190,159,112, 58,233,  9,121,190,135,105,211,183,253,127, 80,113,  7,226,131, 62,251,114,
    140,219,129,185,237,163, 10,109,198, 23, 77,  2,219,143,177, 70,252, 35, 76,238, 27, 92, 43,197, 53,150, 33, 89,203, 48,189, 79,
     41,196, 72, 60,120, 78,221, 40,128,241,166,105,204, 83, 21,100,165,220,179, 57,156,225,143, 21,234,181,211, 73,110,166, 28,239,
    156,  3,248,173, 21,155,254,177, 69,148, 32, 54,250, 40,128,201, 51, 13,142, 86,  8,110, 69,172, 99,132,243, 18,145,230, 95,122,
    210,107, 91,205, 34,139,100,  4,211,116,226,173,138,188,228,155,113,209,125,245,185,204,121,221,  2, 61,161, 46,199,  9,179, 65,
     24, 50,146,231,114, 56,195, 87, 48,186, 14, 95, 65,  6, 90, 31,241, 65, 98, 38,162, 22,251, 41, 83,194,104,124,255, 84,137,223,
    243,164, 81,186, 12,218,239,161,133,246, 74,208,120,236,145, 77,169, 19,193,230, 75, 54,134,153,212, 29,234, 70,173, 36, 56,189,
    119, 15,129, 42,171, 68,122, 18, 38,105,147, 27,162,199, 43,184,214,132, 49,149,106,197, 91,169,114,184,144, 12,215,113,152, 99,
     72,199,214,247, 98,153, 78,229,202,179,220, 52,251,103, 11, 60,111,254,  0,178,216, 11,229, 63, 16,223, 52, 94,163,202,  4,229,
    174, 32, 60,140,  0,192, 30,167, 90, 63,  3,129, 83,176,140,223, 91,157, 80,120, 31,141,246, 36,127, 78,249,133, 22,240, 82, 43,
    253,155, 88,112,237,207, 55,138,244,117,158,191, 33,233,118, 23,203, 37,191,238, 98, 71,175,109,205,158,180, 39, 66,185,142,126,
    104, 10,227,182, 46,126,104,214, 12, 44,235, 99, 67,210, 48,165,244, 66,130, 55,208,163, 47,192, 89,  9,232,101,116,219, 55,194,
    209,168, 74, 27,150, 83, 20,181,145, 76,201,171, 16,151, 75,101,  6,147,181, 19,227,  4,135,242, 26, 59,144,212,165, 30, 92, 17,
    117, 50,132,198,248,172,222, 62,255,108, 26,226,137,247,187,124,198,234,108, 88,151,115, 81,221,154,121,196, 73,  2,245,154,236,
     33,146,217, 65,  8,119, 95, 35,189,155,125, 56, 92,  9,216, 38, 84, 51, 29,168,252, 39, 64,180, 97, 35,254, 48,136,179, 63, 81,
    190, 96,243,107, 41,232,163,133,  1, 86,218, 38,167,112, 61,174,134,222,206, 72,186,215,128,204, 13,225,171, 85,107,205,127,224,
      7,176, 22,157,187, 79,209, 53,235,196, 69,241,206,147, 25,250,157, 17,116,139,  8,102, 23,164, 53,112,141, 24,188, 14, 43,161,
     56,210, 85,125, 58,141, 15,103,175,115, 20,130,183, 79,232,100, 69,192, 93,239, 45,149,245, 77,194,238, 68,214,242, 94,233,111,
    250,131, 36,239,224,201, 30,248,148, 44,160, 97,  6, 47,199,123, 10,228, 55,176,200, 61,228,136, 92,  6,156,124, 37,153, 75,141,
    197, 68,170,  3,109,165, 67, 90,212,225, 62,253,142,110,177, 36,148,166, 24,125, 84,160, 32,118,184, 46,170,101, 61,176,212, 18,
    103,182, 93,149, 45,193,122,138,  5, 82,187, 31,208,222, 58,242, 76,215,109,255,  0,213,106, 16,220,203, 28,252,195,  1,119, 46,
    236, 23,220,253, 80, 17,235,178, 39,114,167,126, 86, 19,162,134, 91,182, 42,142,190, 71,173,247, 59,145, 76,223,136, 88,228,162,
    146,123, 54,135,211, 98, 57,151,245,202, 13,231, 66,193,102,  3,202, 27, 64,231, 96,131, 49,154, 87,127,108, 14, 52,184, 33, 78,
     64, 10,200, 32,160,185,218, 22, 74,104, 51,139,246,152, 45,224,249,119,159,206, 18, 37,226,182,  5,240,166,207,150,244,111,209,
    241, 90,177,110, 71,  7,116,130,227,191,158, 93, 34,115,172,129, 70, 50,178,107,243, 77,200,101, 30,192, 41, 70, 96, 25,130,169,
     42,217,153,230, 40,247,168, 87, 44, 25,175,217,  8,207, 80,188, 15,150, 86,  7,136,168,118,143, 64,216,121,231,178, 58,  4,191,
    105, 14,128, 82,197,140, 63,207,148,255, 68,122,237, 60, 28,232, 95,217,236,189, 57,210, 20,252, 89,159, 11,139,201,254,156, 74,
    143,249, 59, 21,103,235, 28,187,  0,108,137, 84,183,161,106,135,200, 39,123, 29,157, 73, 44,230,175, 50,106, 81, 35,117, 93,224,
     26,164,186,213,174, 49,124, 96,229, 54,196, 20, 40,146,251,  2,167, 62,144,249, 99,221,115,  1,131,188,242,219, 16,171, 49,206,
}};
#if defined(__CUDACC__) || defined(__CUDA__)
static __device__ __constant__ StbnParams stbn_params_device=stbn_params_host;
static __device__ __constant__ StbnLut32 stbn_32x32_device=stbn_32x32_host;
#endif

ACG_HD ACG_ALWAYS_INLINE uint32_t stbn_shift_u32(FirstSample first,int ch) {
#if defined(__CUDA_ARCH__)
    const StbnParams& p=stbn_params_device;
    const uint8_t* lut=stbn_32x32_device.v;
#else
    const StbnParams& p=stbn_params_host;
    const uint8_t* lut=stbn_32x32_host.v;
#endif
    // 1 KB tileable 32x32 Void-and-Cluster blue-noise LUT (sigma=1.9) with 1-bit transpose
    // + toroidal offsets (max pairwise |corr|=0.0229) and Q-independent temporal progression.
    const uint32_t bx=(ch&1)?uint32_t(first.py):uint32_t(first.px);
    const uint32_t by=(ch&1)?uint32_t(first.px):uint32_t(first.py);
    const uint32_t tx=(bx+p.vac_ox[ch])&31u;
    const uint32_t ty=(by+p.vac_oy[ch])&31u;
    const uint32_t v=lut[(ty<<5)|tx];
    const uint32_t frame_off=p.frame_step[ch]*uint32_t(first.frame);
    // Preserve exact bit-for-bit seed_off mapping for primary channels 0..8 while
    // decorrelating bounce-1 channels 9..15 across seeds via bounce-only steps.
    const int seed_ch=(ch<StbnPrimaryChannels)
        ? ((ch+4)%StbnPrimaryChannels)
        : (StbnPrimaryChannels+((ch-StbnPrimaryChannels+3)%(StbnChannels-StbnPrimaryChannels)));
    const uint32_t seed_off=first.key*p.frame_step[seed_ch];
    return ((v<<24)+0x00800000u)+frame_off+seed_off;
}

ACG_HD ACG_ALWAYS_INLINE float primary_stbn_sample(FirstSample first,int ch) {
    const uint32_t step=(ch==StbnRR)?0x9e3779b9u:0xc13fa9a9u;
    const uint32_t word=stbn_shift_u32(first,ch)+step*first.sample;
    return float(word>>8)*0x1p-24f;
}

ACG_HD inline float bounce_stbn_sample(FirstSample first,int ch) {
    const uint32_t step=(ch==StbnIndRR)?0x9e3779b9u:((ch==StbnIndLightSel)?0x8cb92ba7u:0x9b05688du);
    const uint32_t word=stbn_shift_u32(first,ch)+step*first.sample;
    return float(word>>8)*0x1p-24f;
}

ACG_HD inline Vec bounce_light_r2(FirstSample first) {
    const uint32_t u=stbn_shift_u32(first,StbnIndEmitterX)+0xc13fa9a9u*first.sample;
    const uint32_t v=stbn_shift_u32(first,StbnIndEmitterZ)+0x91e10da5u*first.sample;
    return {float(u>>8)*0x1p-24f,0.f,float(v>>8)*0x1p-24f};
}

ACG_HD inline Vec bounce_dir_r2(FirstSample first) {
    // Algebraically independent 2D Kronecker lattice (fract(sqrt(23)), fract(sqrt(73))):
    // optimal 2D spacing across samples 0..15 and maximally decorrelated in 4D from bounce_light_r2.
    const uint32_t u=stbn_shift_u32(first,StbnIndDirU)+0xcbbb9d5fu*first.sample;
    const uint32_t v=stbn_shift_u32(first,StbnIndDirV)+0x8b43d457u*first.sample;
    return {float(u>>8)*0x1p-24f,0.f,float(v>>8)*0x1p-24f};
}
struct PrimaryDirections { uint32_t values[PrimaryDimensions][32]; };

constexpr PrimaryDirections make_primary_directions() {
    PrimaryDirections ds{};
    // The first seven dimensions of the Joe–Kuo direction table.
    constexpr int degrees[]={1,2,3,3,4,4};
    constexpr uint32_t coefficients[]={0,1,1,2,1,4};
    constexpr uint32_t starts[][4]={{1},{1,3},{1,3,1},{1,1,1},{1,1,3,3},{1,3,5,13}};
    for(int bit=0;bit<32;++bit) ds.values[0][bit]=uint32_t(1)<<(31-bit);
    for(int dim=1;dim<PrimaryDimensions;++dim) {
        const int degree=degrees[dim-1];
        auto& v=ds.values[dim];
        for(int i=0;i<degree;++i) v[i]=starts[dim-1][i]<<(31-i);
        for(int i=degree;i<32;++i) {
            v[i]=v[i-degree]^(v[i-degree]>>degree);
            for(int k=1;k<degree;++k)
                if((coefficients[dim-1]>>(degree-1-k))&1u) v[i]^=v[i-k];
        }
    }
    return ds;
}

static constexpr PrimaryDirections primary_host=make_primary_directions();
#if defined(__CUDACC__) || defined(__CUDA__)
static __device__ __constant__ PrimaryDirections primary_device=make_primary_directions();
#endif

// Compact 112-byte high-byte prefix table for samples 0..15 (first 4 Sobol direction
// numbers have zero bits below bit 24), eliminating bit-by-bit ctz loops for 1..16 spp.
struct PrimaryPrefix16 { uint8_t values[PrimaryDimensions][16]; };
constexpr PrimaryPrefix16 make_primary_prefix16() {
    PrimaryPrefix16 p{};
    for(int dim=0;dim<PrimaryDimensions;++dim) {
        for(unsigned sample=1;sample<16u;++sample) {
            unsigned bit=0;
            for(unsigned n=sample;(n&1u)==0;n>>=1) ++bit;
            p.values[dim][sample]=static_cast<uint8_t>(
                p.values[dim][sample-1] ^ static_cast<uint8_t>(primary_host.values[dim][bit]>>24));
        }
    }
    return p;
}
constexpr bool verify_primary_prefix16() {
    for(int dim=0;dim<PrimaryDimensions;++dim)
        for(int bit=0;bit<4;++bit)
            if((primary_host.values[dim][bit]&0x00ffffffu)!=0u) return false;
    return true;
}
static_assert(verify_primary_prefix16(),"First 4 Sobol direction numbers must reside in the high byte");
static constexpr PrimaryPrefix16 primary_prefix16_host=make_primary_prefix16();
#if defined(__CUDACC__) || defined(__CUDA__)
static __device__ __constant__ PrimaryPrefix16 primary_prefix16_device=make_primary_prefix16();
#endif

#ifdef ACG_SOBOL_PREFIX
constexpr unsigned primary_prefix_bits=8;
constexpr unsigned primary_prefix_size=1u<<primary_prefix_bits;
constexpr unsigned primary_prefix_shift=32-primary_prefix_bits;
// The first eight direction numbers have no bits below the high byte.
struct PrimaryPrefix { uint8_t values[PrimaryDimensions][primary_prefix_size]; };
constexpr PrimaryPrefix make_primary_prefix() {
    PrimaryPrefix prefix{};
    for(int dim=0;dim<PrimaryDimensions;++dim) {
        for(unsigned sample=1;sample<primary_prefix_size;++sample) {
            unsigned bit=0;
            for(unsigned n=sample;(n&1u)==0;n>>=1) ++bit;
            const auto direction=uint8_t(primary_host.values[dim][bit]>>primary_prefix_shift);
            prefix.values[dim][sample]=prefix.values[dim][sample-1]^direction;
        }
    }
    return prefix;
}
static constexpr PrimaryPrefix primary_prefix_host=make_primary_prefix();
#if defined(__CUDACC__) || defined(__CUDA__)
static __device__ __constant__ PrimaryPrefix primary_prefix_device=make_primary_prefix();
#endif
#endif

ACG_HD inline float primary_sobol(FirstSample first,PrimaryDimension dimension) {
#if defined(__CUDA_ARCH__)
    const uint32_t* directions=primary_device.values[dimension];
    const uint8_t* prefix16=primary_prefix16_device.values[dimension];
#else
    const uint32_t* directions=primary_host.values[dimension];
    const uint8_t* prefix16=primary_prefix16_host.values[dimension];
#endif
    if(first.stbn) {
        const uint32_t shift=stbn_shift_u32(first,int(dimension));
        if(first.sample<16u) {
            const uint32_t sobol=uint32_t(prefix16[first.sample])<<24;
            return float((sobol+shift)>>8)*0x1p-24f;
        }
        uint32_t sobol=0u;
        uint32_t index=first.sample^(first.sample>>1);
        while(index) {
#if defined(__CUDA_ARCH__)
            const int bit=__ffs(static_cast<int>(index))-1;
#elif defined(_MSC_VER)
            unsigned long bit;
            _BitScanForward(&bit,index);
#else
            const int bit=__builtin_ctz(index);
#endif
            sobol^=directions[bit];
            index&=index-1;
        }
        return float((sobol+shift)>>8)*0x1p-24f;
    }
    uint32_t index=first.sample^(first.sample>>1);
    uint32_t word=hash32(first.key^(0x9e3779b9u*(uint32_t(dimension)+1)));
#ifdef ACG_SOBOL_PREFIX
#if defined(__CUDA_ARCH__)
    const auto& prefix=primary_prefix_device.values[dimension];
#else
    const auto& prefix=primary_prefix_host.values[dimension];
#endif
    if(first.sample<primary_prefix_size) {
        word^=uint32_t(prefix[first.sample])<<primary_prefix_shift;
        return float(word>>8)*0x1p-24f;
    }
    // An odd block sets the top bit of the low Gray word. Looking up the
    // reflected sample complements that bit and preserves all the others.
    constexpr uint32_t low_mask=primary_prefix_size-1;
    uint32_t low=first.sample&low_mask;
    if(first.sample&primary_prefix_size) low^=low_mask;
    word^=uint32_t(prefix[low])<<primary_prefix_shift;
    index&=~low_mask;
#else
    if(first.sample<16u) {
        word^=uint32_t(prefix16[first.sample])<<24;
        return float(word>>8)*0x1p-24f;
    }
#endif
    while(index) {
#if defined(__CUDA_ARCH__)
        const int bit=__ffs(static_cast<int>(index))-1;
#elif defined(_MSC_VER)
        unsigned long bit;
        _BitScanForward(&bit,index);
#else
        const int bit=__builtin_ctz(index);
#endif
        word^=directions[bit];
        index&=index-1;
    }
    return float(word>>8)*0x1p-24f;
}

// Burley 2020 fast hash-based Owen scrambling (6 integer ops, 0 extra state/registers):
// preserves Sobol's dyadic (0,m,2)-net stratification without Cranley-Patterson carry artifacts.
ACG_HD inline uint32_t reverse_bits_u32(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return __brev(x);
#else
    x = ((x & 0x55555555u) << 1) | ((x & 0xAAAAAAAAu) >> 1);
    x = ((x & 0x33333333u) << 2) | ((x & 0xCCCCCCCCu) >> 2);
    x = ((x & 0x0F0F0F0Fu) << 4) | ((x & 0xF0F0F0F0u) >> 4);
    x = ((x & 0x00FF00FFu) << 8) | ((x & 0xFF00FF00u) >> 8);
    return (x << 16) | (x >> 16);
#endif
}

ACG_HD inline uint32_t owen_scramble_u32(uint32_t x, uint32_t seed) {
    x = reverse_bits_u32(x);
    x ^= x * 0x3d20adeau;
    x += seed;
    x *= (seed >> 16) | 1u;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return reverse_bits_u32(x);
}

// On-the-fly Owen-scrambled 1D Sobol sample in [0, 1) for any sample index & dimension (0..13),
// seeded by pixel/frame hash without widening FirstSample.
ACG_HD inline float primary_sobol_owen(uint32_t sample, int dim, uint32_t seed) {
    const int n_dims = int(PrimaryDimensions);
    const int d = (dim >= 0 && dim < n_dims) ? dim : (((dim % n_dims) + n_dims) % n_dims);
#if defined(__CUDA_ARCH__)
    const uint32_t* directions = primary_device.values[d];
    const uint8_t* prefix16 = primary_prefix16_device.values[d];
#else
    const uint32_t* directions = primary_host.values[d];
    const uint8_t* prefix16 = primary_prefix16_host.values[d];
#endif
    uint32_t sobol = 0u;
    if (sample < 16u) {
        sobol = uint32_t(prefix16[sample]) << 24;
    } else {
        uint32_t idx = sample ^ (sample >> 1);
        while (idx) {
#if defined(__CUDA_ARCH__)
            const int bit = __ffs(static_cast<int>(idx)) - 1;
#elif defined(_MSC_VER)
            unsigned long bit;
            _BitScanForward(&bit, idx);
#else
            const int bit = __builtin_ctz(idx);
#endif
            sobol ^= directions[bit];
            idx &= idx - 1u;
        }
    }
    const uint32_t scrambled = owen_scramble_u32(sobol, seed ^ (0x9e3779b9u * (uint32_t(dim) + 1u)));
    return float(scrambled >> 8) * 0x1p-24f;
}
#endif

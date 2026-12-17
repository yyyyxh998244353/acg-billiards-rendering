#ifndef ACG_TOPIC1_EXTRAS_H_INCLUDED
#define ACG_TOPIC1_EXTRAS_H_INCLUDED

// Self-contained opt-in extensions for Topic 1 optional rubric features and
// paired oral-defense ablations. When ExtrasConfig::any_enabled() is false
// (the default), render.cu stays 100% on the untouched Wave-9 fast path
// (0-byte identical across all baseline regression frames).
//
// Features implemented here:
//   - ACG_CAMERA_VIEW=1..6     : perspective showcase cameras (rack, DoF, alpha, mipmap, dispersion, SSS)
//   - ACG_DOF_PINHOLE=1        : zero-aperture pinhole control for perspective DoF comparison
//   - ACG_EXTRAS_NO_AA=1       : pixel-center no-jitter control for Anti-Aliasing comparison
//   - ACG_EXTRAS_OPAQUE_MASK=1 : opaque grille control for Alpha Shadow comparison
//   - ACG_EXTRAS_FLAT=1        : flat-normal control for Normal/Height Map comparison
//   - ACG_EXTRAS_NO_REFRACT=1  : mirror-only glass control for Transmissive Material comparison
//   - ACG_LIGHT_MASK=1|2|3     : 1=point only, 2=area only, 3=both lights
//   - ACG_PRINCIPLED=1         : Disney/Burley Principled BSDF (diffuse, GGX, GTR1 clearcoat, velvet sheen, MIS)
//   - ACG_MIPMAP=1|2           : 10-level precomputed 512x512 mipmap pyramid + footprint trilinear LOD (2=LOD heatmap)
//   - ACG_MIPMAP_L0=1          : Level-0 point-sampled aliasing control for adaptive mipmap ablation
//   - ACG_MIS_ABLATE=0|1|2     : 0=MIS (Power Heuristic), 1=BSDF-only, 2=NEE-only
//   - ACG_VOL_HOMO=1           : Homogeneous participating medium (exp free-flight + HG phase + vol NEE)
//   - ACG_VOL_INHOMO=1         : Inhomogeneous 3D density volume (Woodcock Delta Tracking + Ratio Tracking)
//   - ACG_SSS=1|2              : Random-walk volumetric SSS in translucent balls (1=channel-independent RGB, 2=monochrome)
//   - ACG_DISPERSION=1         : Cauchy spectral chromatic dispersion (380-700 nm CIE XYZ->sRGB) on glass balls
//   - ACG_HDR_ENV=1|2          : Equirectangular HDR skybox + 2D CDF importance sampling & MIS (2=BSDF-only control)
//   - ACG_TOON=1               : Cartoon cel-shading bands + Sobel normal/depth/ID ink silhouette outlines

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "scene.h"

#ifdef ACG_NO_FAST_HOTPATH
namespace acg_scene_detail {
struct BrdfEval { Vec f; float pdf; };
template<bool NeedPdf = true>
ACG_HD inline BrdfEval brdf_eval(const Material& m, Vec n, Vec wo, const Vec& wi, float b, const BrdfView& view) {
    float pdf = 0.f;
    const Vec f = brdf(m, n, wo, wi, b, view, pdf);
    return {f, NeedPdf ? pdf : 0.f};
}
} // namespace acg_scene_detail
#endif

namespace acg_extras {

using namespace acg_scene_detail;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kInvPi = 1.f / kPi;

struct ExtrasConfig {
    int camera_view = 0;         // 0=default overhead, 1=rack low, 2=DoF macro, 3=alpha, 4=mipmap grazing, 5=dispersion/rack rear, 6=SSS cue ball
    int principled = 0;          // 0=off, 1=Disney Principled BSDF
    int mipmap = 0;              // 0=off, 1=trilinear adaptive mipmap, 2=LOD false-color heatmap
    int mipmap_l0 = 0;           // 0=off, 1=force Level 0 point sample (aliasing control)
    int mis_ablate = 0;          // 0=MIS, 1=BSDF-only, 2=NEE-only
    int vol_homo = 0;            // 0=off, 1=homogeneous participating medium
    int vol_inhomo = 0;          // 0=off, 1=inhomogeneous Delta+Ratio tracking medium
    int sss = 0;                 // 0=off, 1=channel-independent RGB random-walk SSS, 2=monochrome SSS control
    int dispersion = 0;          // 0=off, 1=Cauchy spectral chromatic dispersion
    int hdr_env = 0;             // 0=off, 1=HDR skybox + 2D CDF IS + MIS, 2=HDR skybox BSDF-only control
    int toon = 0;                // 0=off, 1=cartoon cel-shading + ink outlines
    int light_mask = 3;          // bit0=point light, bit1=area light (default 3=both)
    bool dof_pinhole = false;    // disable thin-lens aperture in perspective views
    bool no_aa = false;          // disable pixel jitter
    bool opaque_mask = false;    // treat openwork grille as solid (coverage=1)
    bool flat_surfaces = false;  // disable normal/height perturbation
    bool no_refract = false;     // treat glass balls as pure mirrors
    float dof_aperture = 0.f;    // optional override aperture radius (m) for view 2

    bool any_enabled() const noexcept {
        return camera_view != 0 || principled != 0 || mipmap != 0 || mipmap_l0 != 0 ||
               mis_ablate != 0 || vol_homo != 0 || vol_inhomo != 0 || sss != 0 ||
               dispersion != 0 || hdr_env != 0 || toon != 0 || light_mask != 3 ||
               dof_pinhole || no_aa || opaque_mask || flat_surfaces || no_refract;
    }
};

// ============================================================================
// Math & Utility Helpers
// ============================================================================

inline float clampf(float x, float a, float b) noexcept {
    if (!(x >= a)) return a;
    if (x > b) return b;
    return x;
}

inline float luma(Vec c) noexcept {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

inline float schlick_weight(float cos_theta) noexcept {
    const float m = clampf(1.f - cos_theta, 0.f, 1.f);
    const float m2 = m * m;
    return m2 * m2 * m;
}

inline float power_mis(float p_a, float p_b) noexcept {
    if (!(p_a > 0.f && std::isfinite(p_a))) return 0.f;
    if (!(p_b > 0.f && std::isfinite(p_b))) return 1.f;
    const float m = std::max(p_a, p_b);
    const float a = p_a / m;
    const float b = p_b / m;
    return (a * a) / (a * a + b * b);
}

inline Vec mix_vec(Vec a, Vec b, float t) noexcept {
    return a * (1.f - t) + b * t;
}

inline float smoothstep(float e0, float e1, float x) noexcept {
    const float t = clampf((x - e0) / (e1 - e0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

inline Frame make_frame(Vec n) noexcept {
    // Duff et al. (JCGT 2017) branchless orthonormal basis
    const float s = (n.z >= 0.f) ? 1.f : -1.f;
    const float a = -1.f / (s + n.z);
    const float b = n.x * n.y * a;
    return {{1.f + s * n.x * n.x * a, s * b, -s * n.x},
            {b, s + n.y * n.y * a, -n.y},
            n};
}

inline Vec finite_nonneg(Vec v) noexcept {
    return {
        (std::isfinite(v.x) && v.x > 0.f) ? v.x : 0.f,
        (std::isfinite(v.y) && v.y > 0.f) ? v.y : 0.f,
        (std::isfinite(v.z) && v.z > 0.f) ? v.z : 0.f
    };
}

// ============================================================================
// 1. Perspective Showcase Cameras (with Thin-Lens DoF + Pixel Angle Footprint)
// ============================================================================

struct PerspCamera {
    Vec eye, u, v, w; // right, up, forward (unit)
    float tan_half_y;
    float focus_dist;
    float aperture;
};

inline PerspCamera make_persp_camera(int view, float aperture_override, bool pinhole) noexcept {
    Vec eye, target;
    float vfov_deg = 32.f;
    float focus_dist = 0.f;
    float aperture = 0.f;
    switch (view) {
        case 1: // Low-angle hero rack perspective (shows rack, glass, wood rails, screen/sky)
            eye = {0.26f, 0.28f, 0.62f};
            target = {0.75f, 0.04f, -0.05f};
            vfov_deg = 33.f;
            aperture = 0.002f;
            break;
        case 2: // Macro thin-lens Depth-of-Field along ball rack
            eye = {0.36f, 0.115f, 0.34f};
            target = {0.75f, 0.032f, -0.02f};
            vfov_deg = 28.f;
            focus_dist = 0.435f; // sharp focus on front 1-ball (0.635, 0.029, 0.0)
            aperture = aperture_override > 0.f ? aperture_override : 0.022f;
            break;
        case 3: // Alpha shadow close-up on decorative openwork screen & its cast shadow
            eye = {0.79f, 0.46f, -0.10f};
            target = {0.82f, 0.06f, -0.82f};
            vfov_deg = 38.f;
            aperture = 0.f;
            break;
        case 4: // Grazing-angle mipmap showcase stretching along entire 2.54 m table
            eye = {-1.16f, 0.15f, 0.03f};
            target = {0.95f, 0.01f, -0.01f};
            vfov_deg = 34.f;
            aperture = 0.f;
            break;
        case 5: // Macro close-up on crystal glass #6, chrome #15, amber #9, jade #14 for dispersion & caustics
            eye = {1.10f, 0.145f, 0.23f};
            target = {0.815f, 0.028f, -0.015f};
            vfov_deg = 23.f;
            aperture = 0.f;
            break;
        case 6: // Backlit macro close-up on ivory cue ball #0 + nearby balls for SSS glow
        default:
            eye = {-0.38f, 0.095f, 0.14f};
            target = {-0.635f, 0.030f, -0.08f};
            vfov_deg = 22.f;
            aperture = 0.f;
            break;
    }
    const Vec diff = target - eye;
    const float dist = std::sqrt(acg_scene_detail::dot(diff, diff));
    const Vec fwd = diff * (1.f / (dist > 1e-6f ? dist : 1.f));
    const Vec world_up = {0.f, 1.f, 0.f};
    const Vec right = acg_scene_detail::unit(acg_scene_detail::cross(fwd, world_up));
    const Vec up = acg_scene_detail::cross(right, fwd);
    const float tan_hy = std::tan(0.5f * vfov_deg * (acg_scene_detail::pi / 180.f));
    if (focus_dist <= 0.f) focus_dist = dist;
    if (pinhole) aperture = 0.f;
    return {eye, right, up, fwd, tan_hy, focus_dist, aperture};
}

inline Ray sample_extras_camera(int x, int y, int w, int h, float pitch, int stage,
                                const ExtrasConfig& cfg, Rng& rng, float& out_pixel_angle) noexcept {
    const float jx = cfg.no_aa ? 0.5f : rng.next();
    const float jy = cfg.no_aa ? 0.5f : rng.next();
    if (cfg.camera_view == 0) {
        out_pixel_angle = 0.f; // orthographic: use world pitch directly
        if (cfg.no_aa || cfg.dof_pinhole) {
            const Vec raster = acg_scene_detail::camera_plane(float(x) + jx, float(y) + jy, w, h, pitch);
            const Ray guide = acg_scene_detail::camera_guide(raster, stage);
            if (stage == 0 || cfg.dof_pinhole) return guide;
            const float rad = acg_scene_detail::camera_aperture * std::sqrt(rng.next());
            const float ph = rng.next();
            const auto sc = acg_scene_detail::fast_sincos_turn(ph);
            const float u = rad * sc.c, v = rad * sc.s;
            const Vec lens = {u, stage == 2 ? -acg_scene_detail::camera_sin * v : 0.f,
                              stage == 2 ? acg_scene_detail::camera_cos * v : v};
            const float focus = (acg_scene_detail::camera_height - acg_scene_detail::radius) / (-guide.d.y);
            return {guide.o + lens, acg_scene_detail::unit(guide.d * focus - lens)};
        }
        return acg_scene_detail::camera(x, y, w, h, stage, pitch, rng);
    }
    const PerspCamera cam = make_persp_camera(cfg.camera_view, cfg.dof_aperture, cfg.dof_pinhole);
    const float aspect = float(w) / float(h);
    const float ndc_x = (2.f * (float(x) + jx) / float(w) - 1.f) * aspect * cam.tan_half_y;
    const float ndc_y = (1.f - 2.f * (float(y) + jy) / float(h)) * cam.tan_half_y;
    out_pixel_angle = (2.f * cam.tan_half_y) / float(h);
    const Vec dir_pin = acg_scene_detail::unit(cam.w + cam.u * ndc_x + cam.v * ndc_y);
    if (!(cam.aperture > 0.f)) return {cam.eye, dir_pin};
    const float r_lens = cam.aperture * std::sqrt(rng.next());
    const float phi = 2.f * acg_scene_detail::pi * rng.next();
    const Vec lens_off = cam.u * (r_lens * std::cos(phi)) + cam.v * (r_lens * std::sin(phi));
    const float cos_axis = std::max(0.1f, acg_scene_detail::dot(dir_pin, cam.w));
    const Vec focus_pt = cam.eye + dir_pin * (cam.focus_dist / cos_axis);
    return {cam.eye + lens_off, acg_scene_detail::unit(focus_pt - (cam.eye + lens_off))};
}

// ============================================================================
// 2. Adaptive Mipmap Pyramid (10-Level 512x512 Precomputed Pyramid + Trilinear LOD)
// ============================================================================

struct MipmapPyramid {
    static constexpr int kBaseSize = 512;
    static constexpr int kLevels = 10; // 512, 256, 128, 64, 32, 16, 8, 4, 2, 1
    std::array<std::vector<Vec>, kLevels> levels;
    std::array<int, kLevels> sizes{};

    MipmapPyramid() {
        int sz = kBaseSize;
        for (int lv = 0; lv < kLevels; ++lv) {
            sizes[lv] = sz;
            levels[lv].resize(static_cast<size_t>(sz) * static_cast<size_t>(sz));
            sz = std::max(1, sz >> 1);
        }
        // Bake a crisp high-frequency woven billiard cloth + geometric diamond micro-pattern at Level 0.
        // The high-frequency weave + alternating dark/light micro-check produces unmistakable moire
        // aliasing at grazing angles when sampled at Level 0, while the mipmap pyramid filters cleanly.
        constexpr float kPi = 3.14159265358979323846f;
        for (int y = 0; y < kBaseSize; ++y) {
            for (int x = 0; x < kBaseSize; ++x) {
                const float u = (float(x) + 0.5f) / float(kBaseSize);
                const float v = (float(y) + 0.5f) / float(kBaseSize);
                // 32x32 fine geometric checker + 128x128 woven twill threads + subtle gold pin-grid.
                const int cx = static_cast<int>(std::floor(u * 32.f));
                const int cy = static_cast<int>(std::floor(v * 32.f));
                const bool chk = ((cx ^ cy) & 1) != 0;
                const float wx = std::sin(2.f * kPi * 128.f * u);
                const float wy = std::sin(2.f * kPi * 128.f * v);
                const float weave = 0.5f + 0.5f * wx * wy;
                // Fine border stripes every 8th tile for high-contrast edge testing
                const float gx = std::fabs(std::fmod(u * 8.f, 1.f) - 0.5f);
                const float gy = std::fabs(std::fmod(v * 8.f, 1.f) - 0.5f);
                const bool gold_line = (gx > 0.46f) || (gy > 0.46f);
                Vec c = chk ? Vec{0.022f, 0.275f, 0.155f} : Vec{0.048f, 0.145f, 0.088f};
                c = c * (0.72f + 0.56f * weave);
                if (gold_line) c = {0.58f, 0.48f, 0.16f};
                levels[0][static_cast<size_t>(y) * kBaseSize + x] = c;
            }
        }
        // Build hierarchical 2x2 box-filtered mipmap chain (exact energy-preserving downsample).
        for (int lv = 1; lv < kLevels; ++lv) {
            const int dst_sz = sizes[lv];
            const int src_sz = sizes[lv - 1];
            const auto& src = levels[lv - 1];
            auto& dst = levels[lv];
            for (int y = 0; y < dst_sz; ++y) {
                for (int x = 0; x < dst_sz; ++x) {
                    const int sx = x << 1, sy = y << 1;
                    const Vec s00 = src[static_cast<size_t>(sy) * src_sz + sx];
                    const Vec s10 = src[static_cast<size_t>(sy) * src_sz + (sx + 1)];
                    const Vec s01 = src[static_cast<size_t>(sy + 1) * src_sz + sx];
                    const Vec s11 = src[static_cast<size_t>(sy + 1) * src_sz + (sx + 1)];
                    dst[static_cast<size_t>(y) * dst_sz + x] = (s00 + s10 + s01 + s11) * 0.25f;
                }
            }
        }
    }

    Vec sample_level_bilinear(int lv, float u, float v) const noexcept {
        if (!(std::isfinite(u) && std::isfinite(v))) return levels[kLevels - 1][0];
        lv = std::max(0, std::min(kLevels - 1, lv));
        const int sz = sizes[lv];
        const float fu = clampf(u - std::floor(u), 0.f, 0.999999f);
        const float fv = clampf(v - std::floor(v), 0.f, 0.999999f);
        const float px = fu * float(sz) - 0.5f;
        const float py = fv * float(sz) - 0.5f;
        const int x0 = static_cast<int>(std::floor(px));
        const int y0 = static_cast<int>(std::floor(py));
        const float tx = clampf(px - float(x0), 0.f, 1.f);
        const float ty = clampf(py - float(y0), 0.f, 1.f);
        const int mask = sz - 1;
        const int ix0 = x0 & mask, ix1 = (x0 + 1) & mask;
        const int iy0 = y0 & mask, iy1 = (y0 + 1) & mask;
        const auto& img = levels[lv];
        const Vec c00 = img[static_cast<size_t>(iy0) * sz + ix0];
        const Vec c10 = img[static_cast<size_t>(iy0) * sz + ix1];
        const Vec c01 = img[static_cast<size_t>(iy1) * sz + ix0];
        const Vec c11 = img[static_cast<size_t>(iy1) * sz + ix1];
        return mix_vec(mix_vec(c00, c10, tx), mix_vec(c01, c11, tx), ty);
    }

    Vec sample_level0_nearest(float u, float v) const noexcept {
        if (!(std::isfinite(u) && std::isfinite(v))) return levels[kLevels - 1][0];
        const float fu = clampf(u - std::floor(u), 0.f, 0.999999f);
        const float fv = clampf(v - std::floor(v), 0.f, 0.999999f);
        const int ix = static_cast<int>(fu * float(kBaseSize)) & (kBaseSize - 1);
        const int iy = static_cast<int>(fv * float(kBaseSize)) & (kBaseSize - 1);
        return levels[0][static_cast<size_t>(iy) * kBaseSize + ix];
    }

    // Continuous footprint-adaptive trilinear lookup:
    // world_footprint is the projected pixel extent on the surface (metres);
    // tile_size_m is the physical size of one UV repeat (metres).
    Vec sample_trilinear(float u, float v, float world_footprint, float tile_size_m,
                         float* out_lod = nullptr) const noexcept {
        if (!(std::isfinite(world_footprint) && std::isfinite(tile_size_m) && tile_size_m > 0.f)) {
            if (out_lod) *out_lod = float(kLevels - 1);
            return levels[kLevels - 1][0];
        }
        const float texel_fp = std::max(0.5f, (world_footprint / tile_size_m) * float(kBaseSize));
        const float lod = clampf(std::log2(texel_fp), 0.f, float(kLevels - 1));
        if (out_lod) *out_lod = lod;
        const int l0 = std::max(0, std::min(kLevels - 1, static_cast<int>(std::floor(lod))));
        const int l1 = std::min(kLevels - 1, l0 + 1);
        const float frac = clampf(lod - float(l0), 0.f, 1.f);
        if (l0 == l1) return sample_level_bilinear(l0, u, v);
        return mix_vec(sample_level_bilinear(l0, u, v), sample_level_bilinear(l1, u, v), frac);
    }
};

inline const MipmapPyramid& shared_mipmap() {
    static const MipmapPyramid instance;
    return instance;
}

inline Vec lod_heatmap_color(float lod) noexcept {
    // Map LOD in [0, 6] smoothly: blue -> cyan -> green -> yellow -> red
    const float t = clampf(lod / 5.5f, 0.f, 1.f);
    if (t < 0.25f) return mix_vec({0.05f, 0.12f, 0.85f}, {0.02f, 0.72f, 0.85f}, t * 4.f);
    if (t < 0.50f) return mix_vec({0.02f, 0.72f, 0.85f}, {0.10f, 0.82f, 0.18f}, (t - 0.25f) * 4.f);
    if (t < 0.75f) return mix_vec({0.10f, 0.82f, 0.18f}, {0.95f, 0.82f, 0.05f}, (t - 0.50f) * 4.f);
    return mix_vec({0.95f, 0.82f, 0.05f}, {0.92f, 0.12f, 0.06f}, (t - 0.75f) * 4.f);
}

// ============================================================================
// 3. Disney / Burley Principled BSDF (Diffuse + GGX + GTR1 Clearcoat + Sheen)
// ============================================================================

struct PrincipledMat {
    Vec base_color;
    float metallic;
    float roughness;
    float specular;
    float sheen;
    float sheen_tint;
    float clearcoat;
    float clearcoat_roughness;
};

inline PrincipledMat make_principled_material(const Hit& h, const Material& m, int stage) noexcept {
    const float base_luma = luma(m.diffuse);
    const float f0_luma = luma(m.f0);
    // Conductors in ball_finishes.h have diffuse == 0 and colored f0.
    const bool is_metal = (base_luma < 1e-4f && f0_luma > 0.05f);
    if (is_metal) {
        return {m.f0, 1.f, clampf(m.rough, 0.06f, 0.95f), 0.5f, 0.f, 0.f, 0.f, 0.1f};
    }
    if (h.mat == Surface::Felt || h.mat == Surface::CushionCloth) {
        // Billiard baize cloth: rich grazing velvet sheen + soft matte micro-roughness.
        return {m.diffuse, 0.f, clampf(m.rough, 0.55f, 0.96f), 0.22f, 0.85f, 0.30f, 0.f, 0.2f};
    }
    if (h.mat == Surface::Ball && stage == 2) {
        // Lacquered phenolic / glazed / marble / walnut billiard balls: distinct GTR1 clearcoat over base.
        const float cc = (m.rough < 0.60f) ? 0.95f : 0.45f;
        const float cc_r = (m.rough < 0.60f) ? 0.06f : 0.16f;
        return {m.diffuse, 0.f, clampf(m.rough, 0.12f, 0.92f), 0.50f, 0.08f, 0.2f, cc, cc_r};
    }
    if (h.mat == Surface::Timber) {
        // Polished mahogany/walnut rails with protective clearcoat lacquer.
        return {m.diffuse, 0.f, clampf(m.rough, 0.20f, 0.70f), 0.50f, 0.f, 0.f, 0.80f, 0.09f};
    }
    return {m.diffuse, 0.f, clampf(m.rough, 0.15f, 0.95f), 0.45f, 0.05f, 0.f, 0.f, 0.15f};
}

inline float gtr1_D(float ndh, float a) noexcept {
    if (a >= 0.999f) return kInvPi;
    const float a2 = a * a;
    const float t = 1.f + (a2 - 1.f) * ndh * ndh;
    return (a2 - 1.f) / (acg_scene_detail::pi * std::log(a2) * t);
}

inline float gtr2_D(float ndh, float a) noexcept {
    const float a2 = a * a;
    const float t = 1.f + (a2 - 1.f) * ndh * ndh;
    return a2 / (acg_scene_detail::pi * t * t);
}

inline float smith_g_ggx(float ndv, float alpha_g) noexcept {
    const float a2 = alpha_g * alpha_g;
    const float b2 = ndv * ndv;
    return 1.f / (ndv + std::sqrt(a2 + b2 - a2 * b2));
}

inline void principled_lobe_weights(const PrincipledMat& pm, float& p_diff, float& p_spec, float& p_coat) noexcept {
    const float w_diff = (1.f - pm.metallic) * std::max(0.05f, luma(pm.base_color));
    const float w_spec = std::max(0.08f, pm.metallic * std::max(0.25f, luma(pm.base_color)) + (1.f - pm.metallic) * 0.25f * pm.specular);
    const float w_coat = 0.25f * pm.clearcoat;
    const float sum = w_diff + w_spec + w_coat;
    const float inv = sum > 1e-6f ? (1.f / sum) : 1.f;
    p_diff = w_diff * inv;
    p_spec = w_spec * inv;
    p_coat = w_coat * inv;
}

inline BrdfEval principled_eval(const PrincipledMat& pm, Vec n, Vec wo, Vec wi) noexcept {
    const float ndv = acg_scene_detail::dot(n, wo);
    const float ndl = acg_scene_detail::dot(n, wi);
    if (!(ndv > 1e-6f && ndl > 1e-6f)) return {{}, 0.f};
    const Vec h_raw = wo + wi;
    const float h_len2 = acg_scene_detail::dot(h_raw, h_raw);
    if (!(h_len2 > 1e-12f)) return {{}, 0.f};
    const Vec h = h_raw * (1.f / std::sqrt(h_len2));
    const float ndh = clampf(acg_scene_detail::dot(n, h), 0.f, 1.f);
    const float ldh = clampf(acg_scene_detail::dot(wi, h), 0.f, 1.f);
    const float vdh = clampf(acg_scene_detail::dot(wo, h), 1e-6f, 1.f);

    const float fl = schlick_weight(ndl);
    const float fv = schlick_weight(ndv);
    const float fh = schlick_weight(ldh);

    // 1) Burley retro-reflective diffuse + grazing velvet sheen
    const float fd90 = 0.5f + 2.f * pm.roughness * ldh * ldh;
    const float fd = (1.f + (fd90 - 1.f) * fl) * (1.f + (fd90 - 1.f) * fv);
    const float lum = luma(pm.base_color);
    const Vec ctint = lum > 1e-4f ? (pm.base_color * (1.f / lum)) : Vec{1.f, 1.f, 1.f};
    const Vec csheen = mix_vec({1.f, 1.f, 1.f}, ctint, pm.sheen_tint);
    const Vec f_diff = pm.base_color * (kInvPi * fd * (1.f - pm.metallic));
    const Vec f_sheen = csheen * (pm.sheen * fh * (1.f - pm.metallic) * kInvPi);

    // 2) Base metallic/dielectric GGX specular
    const float a_spec = std::max(0.02f, pm.roughness * pm.roughness);
    const Vec f0 = mix_vec(acg_scene_detail::grey(0.08f * pm.specular), pm.base_color, pm.metallic);
    const Vec F_spec = f0 + (Vec{1.f, 1.f, 1.f} - f0) * fh;
    const float D_spec = gtr2_D(ndh, a_spec);
    const float G_spec = smith_g_ggx(ndl, a_spec) * smith_g_ggx(ndv, a_spec);
    // Note: smith_g_ggx already divides by 2*ndv in limit; standard 1/(4*ndl*ndv) uses G = 4*ndl*ndv * smith_g(ndl)*smith_g(ndv).
    // Here G_spec = (G1(l)/(2*ndl)) * (G1(v)/(2*ndv)) = G / (4*ndl*ndv) directly!
    const Vec f_spec = F_spec * (D_spec * G_spec);

    // 3) GTR1 clearcoat lobe (fixed dielectric IOR=1.5 -> F0=0.04, fixed roughness G=0.25)
    // Attenuate base layer by (1 - 0.25 * clearcoat * Fc) so clearcoat + base share energy budget.
    Vec f_coat = {};
    float pdf_coat_term = 0.f;
    float base_atten = 1.f;
    if (pm.clearcoat > 0.f) {
        const float a_coat = clampf(pm.clearcoat_roughness * pm.clearcoat_roughness, 0.015f, 0.99f);
        const float Dc = gtr1_D(ndh, a_coat);
        const float Fc = 0.04f + 0.96f * fh;
        const float Gc = smith_g_ggx(ndl, 0.25f) * smith_g_ggx(ndv, 0.25f);
        f_coat = acg_scene_detail::grey(0.25f * pm.clearcoat * Dc * Fc * Gc);
        pdf_coat_term = (Dc * ndh) / (4.f * vdh);
        base_atten = clampf(1.f - 0.25f * pm.clearcoat * Fc, 0.f, 1.f);
    }

    float p_diff, p_spec, p_coat;
    principled_lobe_weights(pm, p_diff, p_spec, p_coat);
    const float pdf_diff = ndl * kInvPi;
    const float pdf_spec = (D_spec * ndh) / (4.f * vdh);
    const float pdf = p_diff * pdf_diff + p_spec * pdf_spec + p_coat * pdf_coat_term;
    return {finite_nonneg((f_diff + f_sheen + f_spec) * base_atten + f_coat), pdf > 0.f ? pdf : 0.f};
}

inline Vec principled_sample(const PrincipledMat& pm, Vec n, Vec wo, Rng& rng) noexcept {
    float p_diff, p_spec, p_coat;
    principled_lobe_weights(pm, p_diff, p_spec, p_coat);
    const Frame fr = make_frame(n);
    const float choice = rng.next();
    const float u1 = clampf(rng.next(), 1e-6f, 1.f - 1e-6f);
    const float u2 = rng.next();
    const float phi = 2.f * acg_scene_detail::pi * u2;
    if (choice < p_diff) {
        const float r = std::sqrt(u1);
        const float z = std::sqrt(std::max(0.f, 1.f - u1));
        return acg_scene_detail::unit(fr.x * (r * std::cos(phi)) + fr.y * (r * std::sin(phi)) + fr.z * z);
    }
    if (p_coat <= 0.f || choice < p_diff + p_spec) {
        const float a = std::max(0.02f, pm.roughness * pm.roughness);
        const float a2 = a * a;
        const float cos2 = (1.f - u1) / (1.f + (a2 - 1.f) * u1);
        const float cos_t = std::sqrt(clampf(cos2, 0.f, 1.f));
        const float sin_t = std::sqrt(std::max(0.f, 1.f - cos2));
        const Vec h = acg_scene_detail::unit(fr.x * (sin_t * std::cos(phi)) + fr.y * (sin_t * std::sin(phi)) + fr.z * cos_t);
        return acg_scene_detail::unit(h * (2.f * acg_scene_detail::dot(wo, h)) - wo);
    }
    // GTR1 clearcoat sampling
    const float a = clampf(pm.clearcoat_roughness * pm.clearcoat_roughness, 0.015f, 0.99f);
    const float a2 = a * a;
    const float cos2 = (1.f - std::pow(a2, 1.f - u1)) / (1.f - a2);
    const float cos_t = std::sqrt(clampf(cos2, 0.f, 1.f));
    const float sin_t = std::sqrt(std::max(0.f, 1.f - cos2));
    const Vec h = acg_scene_detail::unit(fr.x * (sin_t * std::cos(phi)) + fr.y * (sin_t * std::sin(phi)) + fr.z * cos_t);
    return acg_scene_detail::unit(h * (2.f * acg_scene_detail::dot(wo, h)) - wo);
}

// ============================================================================
// 4. Cauchy Spectral Chromatic Dispersion (380-700 nm, CIE 1931 -> Linear sRGB)
// ============================================================================

inline float cauchy_ior(int ball_slot, float lambda_nm) noexcept {
    const float lam_um = lambda_nm * 0.001f;
    const float inv_l2 = 1.f / (lam_um * lam_um);
    if (ball_slot == acg_scene_detail::amber_ball_slot) {
        return 1.46f + 0.042f * inv_l2; // dispersive warm amber glass
    }
    // High-dispersion flint crystal glass on #6: n(700nm)=1.592, n(550nm)=1.662, n(400nm)=1.824
    return 1.48f + 0.055f * inv_l2;
}

// Analytic CIE 1931 XYZ color matching functions (Wyman, Sloan & Shirley, JCGT 2013).
inline Vec cie_xyz_1931(float lambda_nm) noexcept {
    auto g = [](float x, float mu, float s1, float s2) {
        const float t = (x - mu) * (x < mu ? s1 : s2);
        return std::exp(-0.5f * t * t);
    };
    const float X = 1.056f * g(lambda_nm, 599.8f, 0.0264f, 0.0323f)
                  + 0.362f * g(lambda_nm, 442.0f, 0.0624f, 0.0374f)
                  - 0.065f * g(lambda_nm, 501.1f, 0.0490f, 0.0382f);
    const float Y = 0.821f * g(lambda_nm, 568.8f, 0.0213f, 0.0247f)
                  + 0.286f * g(lambda_nm, 530.9f, 0.0613f, 0.0322f);
    const float Z = 1.217f * g(lambda_nm, 437.0f, 0.0845f, 0.0278f)
                  + 0.681f * g(lambda_nm, 459.0f, 0.0385f, 0.0725f);
    return {X, Y, Z};
}

struct SpectralRgbTable {
    static constexpr int kBins = 64;
    static constexpr float kLamMin = 380.f;
    static constexpr float kLamMax = 700.f;
    Vec weights[kBins];

    SpectralRgbTable() {
        // Compute non-negative clamped linear sRGB spectral response and normalize per-channel
        // so that the uniform average over [380, 700] nm is identically (1, 1, 1).
        Vec sum = {0.f, 0.f, 0.f};
        for (int i = 0; i < kBins; ++i) {
            const float lam = kLamMin + (float(i) + 0.5f) * ((kLamMax - kLamMin) / float(kBins));
            const Vec xyz = cie_xyz_1931(lam);
            // CIE XYZ -> linear sRGB (D65)
            float r =  3.2406f * xyz.x - 1.5372f * xyz.y - 0.4986f * xyz.z;
            float g = -0.9689f * xyz.x + 1.8758f * xyz.y + 0.0415f * xyz.z;
            float b =  0.0557f * xyz.x - 0.2040f * xyz.y + 1.0570f * xyz.z;
            weights[i] = {std::max(0.f, r), std::max(0.f, g), std::max(0.f, b)};
            sum = sum + weights[i];
        }
        const float scale_r = float(kBins) / std::max(1e-6f, sum.x);
        const float scale_g = float(kBins) / std::max(1e-6f, sum.y);
        const float scale_b = float(kBins) / std::max(1e-6f, sum.z);
        for (int i = 0; i < kBins; ++i) {
            weights[i] = {weights[i].x * scale_r, weights[i].y * scale_g, weights[i].z * scale_b};
        }
    }

    Vec eval(float lambda_nm) const noexcept {
        if (!std::isfinite(lambda_nm)) return {1.f, 1.f, 1.f};
        const float u = clampf((lambda_nm - kLamMin) / (kLamMax - kLamMin), 0.f, 0.999999f);
        const float f = u * float(kBins) - 0.5f;
        const int i0 = std::max(0, std::min(kBins - 1, static_cast<int>(std::floor(f))));
        const int i1 = std::min(kBins - 1, i0 + 1);
        const float t = clampf(f - float(i0), 0.f, 1.f);
        return mix_vec(weights[i0], weights[i1], t);
    }
};

inline const SpectralRgbTable& shared_spectral_table() {
    static const SpectralRgbTable table;
    return table;
}

// ============================================================================
// 5. Equirectangular HDR Skybox + 2D Piecewise-Constant CDF Importance Sampling
// ============================================================================

struct HdrEnvMap {
    static constexpr int kW = 256;
    static constexpr int kH = 128;
    std::vector<Vec> pixels;
    std::vector<float> marginal_cdf; // size kH + 1
    std::vector<float> cond_cdf;     // size kH * (kW + 1)
    std::vector<float> row_domega;   // exact solid angle of each cell in row v: (2*pi/kW)*(cos(t0)-cos(t1))

    HdrEnvMap()
        : pixels(static_cast<size_t>(kW) * kH),
          marginal_cdf(kH + 1, 0.f),
          cond_cdf(static_cast<size_t>(kH) * (kW + 1), 0.f),
          row_domega(kH, 1.f) {
        constexpr double kPiD = 3.14159265358979323846;
        const Vec sun_dir = acg_scene_detail::unit({-0.56f, 0.54f, -0.63f});
        const Vec warm_box_dir = acg_scene_detail::unit({0.68f, 0.62f, 0.39f});
        const Vec cool_box_dir = acg_scene_detail::unit({-0.15f, 0.85f, 0.50f});

        double sum_all = 0.0;
        for (int v = 0; v < kH; ++v) {
            const double th0 = double(v) * (kPiD / double(kH));
            const double th1 = double(v + 1) * (kPiD / double(kH));
            const double d_cos = std::max(1e-12, std::cos(th0) - std::cos(th1));
            const double d_omega = (2.0 * kPiD / double(kW)) * d_cos;
            row_domega[v] = static_cast<float>(d_omega);
            const float theta_mid = static_cast<float>(0.5 * (th0 + th1));
            const float sin_t = std::sin(theta_mid);
            const float cos_t = std::cos(theta_mid);
            double row_sum = 0.0;
            const size_t row_off = static_cast<size_t>(v) * (kW + 1);
            cond_cdf[row_off] = 0.f;
            for (int u = 0; u < kW; ++u) {
                const float phi = static_cast<float>((double(u) + 0.5) * (2.0 * kPiD / double(kW)));
                const Vec d = {sin_t * std::cos(phi), cos_t, sin_t * std::sin(phi)};
                Vec rad{};
                if (d.y >= 0.f) {
                    const float h_t = std::pow(1.f - clampf(d.y, 0.f, 1.f), 2.4f);
                    rad = mix_vec({0.10f, 0.26f, 0.68f}, {1.25f, 0.68f, 0.34f}, h_t);
                    const float cs = std::max(0.f, acg_scene_detail::dot(d, sun_dir));
                    rad = rad + Vec{1.8f, 1.05f, 0.45f} * std::pow(cs, 18.f);
                    if (cs > 0.9945f) {
                        const float disk = smoothstep(0.9945f, 0.9975f, cs);
                        rad = rad + Vec{195.f, 138.f, 76.f} * disk;
                    }
                    const float cw = std::max(0.f, acg_scene_detail::dot(d, warm_box_dir));
                    if (cw > 0.94f) rad = rad + Vec{10.5f, 7.2f, 4.2f} * smoothstep(0.94f, 0.965f, cw);
                    const float cc = std::max(0.f, acg_scene_detail::dot(d, cool_box_dir));
                    if (cc > 0.92f) rad = rad + Vec{4.8f, 6.8f, 11.0f} * smoothstep(0.92f, 0.95f, cc);
                } else {
                    const float g_t = std::pow(1.f - clampf(-d.y, 0.f, 1.f), 2.0f);
                    rad = mix_vec({0.07f, 0.06f, 0.055f}, {0.32f, 0.24f, 0.18f}, g_t);
                }
                pixels[static_cast<size_t>(v) * kW + u] = rad;
                // Weight directly by exact cell solid angle * luminance (no pole singularity).
                const double w_uv = std::max(1e-7, double(luma(rad))) * d_omega;
                row_sum += w_uv;
                cond_cdf[row_off + static_cast<size_t>(u + 1)] = static_cast<float>(row_sum);
            }
            if (row_sum > 0.0) {
                const float inv_r = static_cast<float>(1.0 / row_sum);
                for (int u = 1; u <= kW; ++u) cond_cdf[row_off + static_cast<size_t>(u)] *= inv_r;
                cond_cdf[row_off + kW] = 1.f;
            }
            sum_all += row_sum;
            marginal_cdf[v + 1] = static_cast<float>(sum_all);
        }
        const double inv_all = sum_all > 0.0 ? (1.0 / sum_all) : 1.0;
        for (int v = 1; v <= kH; ++v) marginal_cdf[v] = static_cast<float>(double(marginal_cdf[v]) * inv_all);
        marginal_cdf[kH] = 1.f;
    }

    static bool dir_to_cell(Vec dir, int& out_u, int& out_v) noexcept {
        if (!(std::isfinite(dir.x) && std::isfinite(dir.y) && std::isfinite(dir.z))) return false;
        const float len2 = acg_scene_detail::dot(dir, dir);
        if (!(len2 > 1e-12f)) return false;
        const float inv_len = 1.f / std::sqrt(len2);
        const float cos_t = clampf(dir.y * inv_len, -1.f, 1.f);
        const float theta = std::acos(cos_t);
        float phi = std::atan2(dir.z * inv_len, dir.x * inv_len);
        if (phi < 0.f) phi += 2.f * kPi;
        const float fu = clampf(phi / (2.f * kPi), 0.f, 0.999999f);
        const float fv = clampf(theta / kPi, 0.f, 0.999999f);
        out_u = std::min(kW - 1, std::max(0, static_cast<int>(fu * float(kW))));
        out_v = std::min(kH - 1, std::max(0, static_cast<int>(fv * float(kH))));
        return true;
    }

    float cell_pdf(int u, int v) const noexcept {
        const size_t row_off = static_cast<size_t>(v) * (kW + 1);
        const float p_v = std::max(0.f, marginal_cdf[v + 1] - marginal_cdf[v]);
        const float p_u_given_v = std::max(0.f, cond_cdf[row_off + static_cast<size_t>(u + 1)] - cond_cdf[row_off + static_cast<size_t>(u)]);
        return (p_v * p_u_given_v) / std::max(1e-12f, row_domega[v]);
    }

    Vec eval(Vec dir) const noexcept {
        int u = 0, v = 0;
        if (!dir_to_cell(dir, u, v)) return {};
        return pixels[static_cast<size_t>(v) * kW + u];
    }

    float pdf(Vec dir) const noexcept {
        int u = 0, v = 0;
        if (!dir_to_cell(dir, u, v)) return 0.f;
        return cell_pdf(u, v);
    }

    // Exact uniform-in-solid-angle sampling inside the selected (u, v) cell.
    // Returns identical radiance & solid-angle PDF as eval(dir)/pdf(dir) even at poles!
    Vec sample(float u1, float u2, Vec& out_rad, float& out_pdf) const noexcept {
        u1 = clampf(u1, 0.f, 0.999999f);
        u2 = clampf(u2, 0.f, 0.999999f);
        int lo = 0, hi = kH;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (marginal_cdf[mid] <= u1) lo = mid; else hi = mid;
        }
        const int v = std::min(kH - 1, lo);
        const float dv = std::max(1e-8f, marginal_cdf[v + 1] - marginal_cdf[v]);
        const float sub_v = clampf((u1 - marginal_cdf[v]) / dv, 1e-5f, 1.f - 1e-5f);

        const size_t row_off = static_cast<size_t>(v) * (kW + 1);
        lo = 0; hi = kW;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (cond_cdf[row_off + static_cast<size_t>(mid)] <= u2) lo = mid; else hi = mid;
        }
        const int u = std::min(kW - 1, lo);
        const float du = std::max(1e-8f, cond_cdf[row_off + static_cast<size_t>(u + 1)] - cond_cdf[row_off + static_cast<size_t>(u)]);
        const float sub_u = clampf((u2 - cond_cdf[row_off + static_cast<size_t>(u)]) / du, 1e-5f, 1.f - 1e-5f);

        // Uniform in cos(theta) within row v -> exact constant solid-angle density inside cell (u, v)
        const float th0 = float(v) * (kPi / float(kH));
        const float th1 = float(v + 1) * (kPi / float(kH));
        const float c0 = std::cos(th0), c1 = std::cos(th1);
        const float cos_t = clampf(c0 + (c1 - c0) * sub_v, -1.f, 1.f);
        const float sin_t = std::sqrt(std::max(0.f, 1.f - cos_t * cos_t));
        const float phi = (float(u) + sub_u) * (2.f * kPi / float(kW));
        const Vec dir = {sin_t * std::cos(phi), cos_t, sin_t * std::sin(phi)};
        out_rad = pixels[static_cast<size_t>(v) * kW + u];
        out_pdf = cell_pdf(u, v);
        return dir;
    }
};

inline const HdrEnvMap& shared_hdr_env() {
    static const HdrEnvMap env;
    return env;
}

// ============================================================================
// 6. Participating Media (Homogeneous + Inhomogeneous Delta/Ratio Tracking)
// ============================================================================

inline constexpr Box kVolumeBox = {{-1.55f, 0.002f, -0.95f}, {1.55f, 1.36f, 0.95f}};
inline constexpr float kHomoSigmaS = 0.165f;
inline constexpr float kHomoSigmaA = 0.015f;
inline constexpr float kHomoSigmaT = kHomoSigmaS + kHomoSigmaA;
inline constexpr float kHomoG = 0.55f;

inline constexpr float kInhomoSigmaMax = 0.88f;
inline constexpr float kInhomoAlbedo = 0.95f;
inline constexpr float kInhomoG = 0.58f;

inline bool intersect_box_span(Ray r, Box b, float t_min, float t_max, float& ta, float& tb) noexcept {
    float t0 = t_min, t1 = t_max;
    const float ro[3] = {r.o.x, r.o.y, r.o.z};
    const float rd[3] = {r.d.x, r.d.y, r.d.z};
    const float ba[3] = {b.a.x, b.a.y, b.a.z};
    const float bb[3] = {b.b.x, b.b.y, b.b.z};
    for (int ax = 0; ax < 3; ++ax) {
        if (std::fabs(rd[ax]) < 1e-12f) {
            if (ro[ax] < ba[ax] || ro[ax] > bb[ax]) return false;
            continue;
        }
        const float inv = 1.f / rd[ax];
        float s0 = (ba[ax] - ro[ax]) * inv;
        float s1 = (bb[ax] - ro[ax]) * inv;
        if (s0 > s1) std::swap(s0, s1);
        t0 = std::max(t0, s0);
        t1 = std::min(t1, s1);
        if (!(t1 > t0)) return false;
    }
    ta = t0;
    tb = t1;
    return true;
}

inline float hash3_f(int x, int y, int z) noexcept {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u + static_cast<uint32_t>(z) * 2147483647u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return float((h ^ (h >> 16)) & 0xffffffu) * (1.f / 16777216.f);
}

inline float value_noise_3d(Vec p) noexcept {
    if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))) return 0.f;
    const float px = clampf(p.x, -1e5f, 1e5f);
    const float py = clampf(p.y, -1e5f, 1e5f);
    const float pz = clampf(p.z, -1e5f, 1e5f);
    const int ix = static_cast<int>(std::floor(px));
    const int iy = static_cast<int>(std::floor(py));
    const int iz = static_cast<int>(std::floor(pz));
    const float fx = px - float(ix), fy = py - float(iy), fz = pz - float(iz);
    const float ux = fx * fx * (3.f - 2.f * fx);
    const float uy = fy * fy * (3.f - 2.f * fy);
    const float uz = fz * fz * (3.f - 2.f * fz);
    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
    const float c000 = hash3_f(ix, iy, iz),         c100 = hash3_f(ix + 1, iy, iz);
    const float c010 = hash3_f(ix, iy + 1, iz),     c110 = hash3_f(ix + 1, iy + 1, iz);
    const float c001 = hash3_f(ix, iy, iz + 1),     c101 = hash3_f(ix + 1, iy, iz + 1);
    const float c011 = hash3_f(ix, iy + 1, iz + 1), c111 = hash3_f(ix + 1, iy + 1, iz + 1);
    const float x00 = lerp(c000, c100, ux), x10 = lerp(c010, c110, ux);
    const float x01 = lerp(c001, c101, ux), x11 = lerp(c011, c111, ux);
    return lerp(lerp(x00, x10, uy), lerp(x01, x11, uy), uz);
}

// Spatially varying normalized density in [0, 1] for rising turbulent billiard-chalk plumes under lamp.
inline float inhomo_density(Vec p) noexcept {
    if (p.x < kVolumeBox.a.x || p.x > kVolumeBox.b.x ||
        p.y < kVolumeBox.a.y || p.y > kVolumeBox.b.y ||
        p.z < kVolumeBox.a.z || p.z > kVolumeBox.b.z) return 0.f;
    // Envelope covering the table, rack, and overhead lamp cone (tapered below lamp to prevent near-lamp spikes)
    const float rx = (p.x - 0.55f) / 1.25f;
    const float rz = (p.z + 0.22f) / 0.82f;
    const float radial = std::exp(-0.48f * (rx * rx + rz * rz));
    const float height_env = smoothstep(0.005f, 0.06f, p.y) * smoothstep(1.18f, 0.42f, p.y);
    // Coherent rising turbulent plume structure: domain-warped 3-octave smooth fBM + billowing shafts
    const Vec q = {p.x * 1.90f, p.y * 2.35f, p.z * 1.90f};
    const Vec warp = {
        value_noise_3d(q * 0.95f + Vec{1.7f, 3.1f, 5.2f}) - 0.5f,
        value_noise_3d(q * 0.95f + Vec{7.3f, 2.4f, 1.9f}) - 0.5f,
        value_noise_3d(q * 0.95f + Vec{3.8f, 6.5f, 8.1f}) - 0.5f
    };
    const Vec qw = q + warp * 1.35f;
    const float fbm = 0.58f * value_noise_3d(qw)
                    + 0.28f * value_noise_3d(qw * 2.05f + Vec{4.3f, 1.7f, 2.9f})
                    + 0.14f * value_noise_3d(qw * 4.10f + Vec{9.1f, 5.4f, 6.2f});
    // Rising billowing column modulation creates unmistakable alternating dense smoke plumes & clear air lanes
    const float swirl = 0.5f + 0.5f * std::sin(p.x * 4.6f - p.z * 2.4f + p.y * 1.8f + 3.2f * warp.x);
    const float field = 0.62f * fbm + 0.38f * swirl;
    const float wisps = smoothstep(0.49f, 0.65f, field);
    return clampf(radial * height_env * wisps, 0.f, 1.f);
}

inline float hg_phase(float cos_theta, float g) noexcept {
    const float g2 = g * g;
    const float denom = 1.f + g2 - 2.f * g * cos_theta;
    return (1.f - g2) / (4.f * acg_scene_detail::pi * denom * std::sqrt(std::max(1e-6f, denom)));
}

inline Vec sample_hg(Vec wi_in, float g, Rng& rng) noexcept {
    const float u1 = clampf(rng.next(), 1e-6f, 1.f - 1e-6f);
    const float u2 = rng.next();
    float cos_t;
    if (std::fabs(g) < 1e-3f) {
        cos_t = 1.f - 2.f * u1;
    } else {
        const float sq = (1.f - g * g) / (1.f - g + 2.f * g * u1);
        cos_t = clampf((1.f + g * g - sq * sq) / (2.f * g), -1.f, 1.f);
    }
    const float sin_t = std::sqrt(std::max(0.f, 1.f - cos_t * cos_t));
    const float phi = 2.f * acg_scene_detail::pi * u2;
    const Frame fr = make_frame(wi_in);
    return acg_scene_detail::unit(fr.x * (sin_t * std::cos(phi)) + fr.y * (sin_t * std::sin(phi)) + fr.z * cos_t);
}

// Unbiased volumetric transmittance along ray [eps, dist] through active medium.
inline float volume_transmittance(Ray r, float dist, const ExtrasConfig& cfg, Rng& rng) noexcept {
    float ta = 0.f, tb = 0.f;
    if (!intersect_box_span(r, kVolumeBox, acg_scene_detail::eps, dist, ta, tb)) return 1.f;
    if (cfg.vol_inhomo) {
        // Ratio Tracking (Novak et al. 2014): E[T] = exp(-integral sigma_t(s) ds)
        float T = 1.f;
        float t = ta;
        for (int iter = 0; iter < 512; ++iter) {
            const float u = std::max(1e-6f, 1.f - rng.next());
            t += -std::log(u) / kInhomoSigmaMax;
            if (t >= tb) break;
            const float rho = inhomo_density(r.o + r.d * t);
            T *= (1.f - rho);
        }
        return clampf(T, 0.f, 1.f);
    }
    if (cfg.vol_homo) {
        return std::exp(-kHomoSigmaT * (tb - ta));
    }
    return 1.f;
}

// Sample free-flight scatter distance inside active medium.
// Returns true if a real scatter occurs before t_max, setting out_t and out_albedo.
inline bool sample_volume_scatter(Ray r, float t_max, const ExtrasConfig& cfg, Rng& rng,
                                  float& out_t, float& out_albedo, float& out_g) noexcept {
    float ta = 0.f, tb = 0.f;
    if (!intersect_box_span(r, kVolumeBox, acg_scene_detail::eps, t_max, ta, tb)) return false;
    if (cfg.vol_inhomo) {
        // Woodcock Delta Tracking
        float t = ta;
        for (int iter = 0; iter < 512; ++iter) {
            const float u = std::max(1e-6f, 1.f - rng.next());
            t += -std::log(u) / kInhomoSigmaMax;
            if (t >= tb) return false;
            const float rho = inhomo_density(r.o + r.d * t);
            if (rng.next() < rho) {
                out_t = t;
                out_albedo = kInhomoAlbedo;
                out_g = kInhomoG;
                return true;
            }
        }
        return false;
    }
    if (cfg.vol_homo) {
        const float u = std::max(1e-6f, 1.f - rng.next());
        const float t = ta - std::log(u) / kHomoSigmaT;
        if (t < tb) {
            out_t = t;
            out_albedo = kHomoSigmaS / kHomoSigmaT;
            out_g = kHomoG;
            return true;
        }
        return false;
    }
    return false;
}

// ============================================================================
// 7. Random-Walk Volumetric Subsurface Scattering (Channel-Independent RGB MIS)
// ============================================================================

struct SssProfile {
    bool enabled;
    Vec sigma_t; // m^-1 per RGB channel
    Vec albedo;  // single-scattering albedo per RGB channel
    float g;     // HG anisotropy
    float ior;   // dielectric shell IOR
};

inline SssProfile sss_profile_for_ball(int slot, int sss_mode) noexcept {
    if (sss_mode == 0) return {false, {}, {}, 0.f, 1.45f};
    // Translucent showcase balls: #0 ivory cue ball, #14 emerald jade, #1 alabaster, #7 ruby-amber wax
    if (slot == 0) {
        if (sss_mode == 2) return {true, {110.f, 110.f, 110.f}, {0.972f, 0.962f, 0.942f}, 0.25f, 1.45f};
        // Channel-independent RGB ivory: red penetrates ~18 mm, green ~9.8 mm, blue ~5.7 mm -> creamy ivory + warm amber-peach rim!
        return {true, {56.f, 102.f, 175.f}, {0.990f, 0.964f, 0.905f}, 0.25f, 1.45f};
    }
    if (slot == 14) {
        if (sss_mode == 2) return {true, {110.f, 110.f, 110.f}, {0.78f, 0.970f, 0.86f}, 0.25f, 1.50f};
        // Channel-independent jade: green penetrates ~17 mm while red/blue attenuate -> luminous translucent emerald jade!
        return {true, {155.f, 58.f, 128.f}, {0.82f, 0.986f, 0.915f}, 0.25f, 1.50f};
    }
    if (slot == 1) {
        if (sss_mode == 2) return {true, {115.f, 115.f, 115.f}, {0.965f, 0.945f, 0.895f}, 0.20f, 1.45f};
        // Warm translucent alabaster
        return {true, {68.f, 102.f, 162.f}, {0.988f, 0.970f, 0.918f}, 0.20f, 1.45f};
    }
    if (slot == 7) {
        if (sss_mode == 2) return {true, {115.f, 115.f, 115.f}, {0.970f, 0.80f, 0.74f}, 0.25f, 1.48f};
        // Warm translucent ruby/carnelian resin
        return {true, {54.f, 145.f, 188.f}, {0.988f, 0.875f, 0.805f}, 0.25f, 1.48f};
    }
    return {false, {}, {}, 0.f, 1.45f};
}

// Compute distance from point strictly inside sphere (center, r) along unit direction d to inner wall.
inline bool sphere_exit_t(Vec o, Vec d, Vec center, float r, float& out_t) noexcept {
    const Vec m = o - center;
    const float b = acg_scene_detail::dot(m, d);
    const float c = acg_scene_detail::dot(m, m) - r * r;
    const float disc = b * b - c;
    if (!(disc >= 0.f)) return false;
    const float t = -b + std::sqrt(disc);
    if (!(t > 0.f)) return false;
    out_t = t;
    return true;
}

// Shared unbiased per-step Hero-Channel MIS 3D random walk inside an analytic sphere.
// Throughput-weighted channel probabilities p_c = beta_c / sum(beta) are strictly unbiased
// (identical expectation to uniform 1/3) while bounding sum(beta) <= sum(beta_init) at every step.
inline bool random_walk_sss_core(Vec entry_p, Vec entry_dir, int slot, const Balls& balls,
                                 const SssProfile& prof, Rng& rng, Vec& beta,
                                 Vec& out_exit_p, Vec& out_exit_n, Vec& out_snell_dir,
                                 float& out_walk_dist) noexcept {
    const Vec center = balls.c[slot];
    const float rad = acg_scene_detail::radius;
    Vec p = entry_p;
    Vec d = entry_dir;
    float walk_dist = 0.f;
    beta = finite_nonneg(beta);
    const float init_sum = beta.x + beta.y + beta.z;
    if (!(init_sum > 1e-12f && std::isfinite(init_sum))) return false;
    const float st[3] = {std::max(1e-3f, prof.sigma_t.x),
                         std::max(1e-3f, prof.sigma_t.y),
                         std::max(1e-3f, prof.sigma_t.z)};
    const float ss[3] = {st[0] * prof.albedo.x, st[1] * prof.albedo.y, st[2] * prof.albedo.z};

    for (int step = 0; step < 256; ++step) {
        float t_exit = 0.f;
        if (!sphere_exit_t(p, d, center, rad, t_exit)) return false;
        const float s_beta = beta.x + beta.y + beta.z;
        if (!(s_beta > 1e-12f && std::isfinite(s_beta))) return false;
        const float inv_s = 1.f / s_beta;
        const float p0 = clampf(beta.x * inv_s, 0.f, 1.f);
        const float p1 = clampf(beta.y * inv_s, 0.f, 1.f - p0);
        const float p2 = std::max(0.f, 1.f - p0 - p1);
        const float u_ch = rng.next();
        const int ch = (u_ch < p0) ? 0 : ((u_ch < p0 + p1) ? 1 : 2);
        const float u = std::max(1e-6f, 1.f - rng.next());
        const float t_walk = -std::log(u) / st[ch];

        if (t_walk < t_exit) {
            const float Tr0 = std::exp(-st[0] * t_walk);
            const float Tr1 = std::exp(-st[1] * t_walk);
            const float Tr2 = std::exp(-st[2] * t_walk);
            const float pdf = p0 * st[0] * Tr0 + p1 * st[1] * Tr1 + p2 * st[2] * Tr2;
            if (!(pdf > 1e-20f && std::isfinite(pdf))) return false;
            const float inv_p = 1.f / pdf;
            beta = finite_nonneg({beta.x * (ss[0] * Tr0 * inv_p),
                                  beta.y * (ss[1] * Tr1 * inv_p),
                                  beta.z * (ss[2] * Tr2 * inv_p)});
            walk_dist += t_walk;
            p = p + d * t_walk;
            d = sample_hg(d, prof.g, rng);
            if (step >= 64) {
                const float cur_sum = beta.x + beta.y + beta.z;
                const float surv = clampf(cur_sum / init_sum, 0.05f, 0.98f);
                if (rng.next() >= surv) return false;
                beta = beta * (1.f / surv);
            }
        } else {
            const float Tr0 = std::exp(-st[0] * t_exit);
            const float Tr1 = std::exp(-st[1] * t_exit);
            const float Tr2 = std::exp(-st[2] * t_exit);
            const float pdf = p0 * Tr0 + p1 * Tr1 + p2 * Tr2;
            if (!(pdf > 1e-20f && std::isfinite(pdf))) return false;
            const float inv_p = 1.f / pdf;
            beta = finite_nonneg({beta.x * (Tr0 * inv_p),
                                  beta.y * (Tr1 * inv_p),
                                  beta.z * (Tr2 * inv_p)});
            walk_dist += t_exit;
            p = p + d * t_exit;
            const Vec outward_n = acg_scene_detail::unit(p - center);
            const Vec inward_n = -outward_n;
            const auto optics = acg_scene_detail::glass_interface(d, inward_n, false, prof.ior);
            if (rng.next() < optics.reflectance) {
                d = acg_scene_detail::unit(d + inward_n * (2.f * optics.incident_cosine));
                p = p + inward_n * acg_scene_detail::eps;
            } else {
                out_exit_p = p + outward_n * acg_scene_detail::eps;
                out_exit_n = outward_n;
                out_snell_dir = acg_scene_detail::glass_transmission_direction(d, inward_n, optics);
                out_walk_dist = walk_dist;
                return true;
            }
        }
    }
    return false;
}

// Perform Hero-Channel MIS Random Walk inside an analytic sphere with consistent smooth dielectric shell.
// Returns true if the ray exits the sphere back into air along the Snell-transmitted ray (out_ray).
inline bool random_walk_sss_sphere(Vec entry_p, Vec entry_dir, int slot, const Balls& balls,
                                   const SssProfile& prof, Rng& rng, Vec& beta,
                                   Ray& out_ray) noexcept {
    Vec exit_p{}, exit_n{}, snell_dir{};
    float walk_dist = 0.f;
    if (!random_walk_sss_core(entry_p, entry_dir, slot, balls, prof, rng, beta,
                              exit_p, exit_n, snell_dir, walk_dist)) {
        return false;
    }
    out_ray = {exit_p, snell_dir};
    return true;
}

// Perform unbiased Hero-Channel MIS Random Walk inside an analytic sphere and return exit position,
// outward surface normal, and walked distance for direct exit NEE + cosine-hemisphere continuation.
inline bool random_walk_sss_exit(Vec entry_p, Vec entry_dir, int slot, const Balls& balls,
                                 const SssProfile& prof, Rng& rng, Vec& beta,
                                 Vec& out_exit_p, Vec& out_exit_n,
                                 float& out_walk_dist) noexcept {
    Vec snell_dir{};
    return random_walk_sss_core(entry_p, entry_dir, slot, balls, prof, rng, beta,
                                out_exit_p, out_exit_n, snell_dir, out_walk_dist);
}

// ============================================================================
// 8. Unified Extended Path Tracer (for Opt-In Topic 1 Features & Ablations)
// ============================================================================

inline bool intersect_scene_extras(Ray r, const Balls& balls, int stage, const ExtrasConfig& cfg,
                                   Rng& rng, Hit& out_hit, bool& out_escaped_to_sky) noexcept {
    out_escaped_to_sky = false;
    float t0 = acg_scene_detail::eps;
    for (int step = 0; step < 8; ++step) {
        Hit h{};
        if (!acg_scene_detail::intersect(r, balls, stage, t0, acg_scene_detail::far_t, h)) {
            out_escaped_to_sky = (cfg.hdr_env > 0);
            return false;
        }
        if (cfg.hdr_env > 0) {
            if (h.mat == Surface::Wall || h.mat == Surface::Ceiling || h.mat == Surface::Lamp) {
                out_escaped_to_sky = true;
                return false;
            }
            if (h.mat == Surface::Floor) {
                const Vec hp = r.o + r.d * h.t;
                if (std::fabs(hp.x) > 1.78f || std::fabs(hp.z) > 1.18f) {
                    out_escaped_to_sky = true;
                    return false;
                }
            }
        }
        if (h.mat == Surface::Grille && !cfg.opaque_mask) {
            const float cov = acg_scene_detail::coverage(r.o + r.d * h.t);
            if (rng.next() >= cov) {
                t0 = h.t + acg_scene_detail::eps;
                continue;
            }
        }
        out_hit = h;
        return true;
    }
    return false;
}

inline float visibility_extras(Vec origin, Vec target, const Balls& balls, int stage,
                               const ExtrasConfig& cfg, Rng& rng, bool target_is_dir = false) noexcept {
    Vec d;
    float dist;
    if (target_is_dir) {
        d = target;
        dist = 1e4f;
    } else {
        const Vec delta = target - origin;
        dist = std::sqrt(acg_scene_detail::dot(delta, delta));
        if (!(dist > 2.f * acg_scene_detail::eps)) return 1.f;
        d = delta * (1.f / dist);
    }
    float trans = 1.f;
    float t0 = acg_scene_detail::eps;
    const float limit = target_is_dir ? acg_scene_detail::far_t : (dist - 2.f * acg_scene_detail::eps);
    const Ray shadow_ray = {origin, d};
    for (int step = 0; step < 8; ++step) {
        Hit h{};
        if (!acg_scene_detail::intersect(shadow_ray, balls, stage, t0, limit, h)) break;
        if (cfg.hdr_env > 0) {
            if (h.mat == Surface::Wall || h.mat == Surface::Ceiling || h.mat == Surface::Lamp) {
                break;
            }
            if (h.mat == Surface::Floor) {
                const Vec hp = origin + d * h.t;
                if (std::fabs(hp.x) > 1.78f || std::fabs(hp.z) > 1.18f) {
                    break;
                }
            }
        }
        if (h.mat == Surface::Grille && !cfg.opaque_mask) {
            const float cov = acg_scene_detail::coverage(origin + d * h.t);
            trans *= (1.f - cov);
            if (trans <= 1e-4f) return 0.f;
            t0 = h.t + acg_scene_detail::eps;
            continue;
        }
        return 0.f;
    }
    if (cfg.vol_homo || cfg.vol_inhomo) {
        trans *= volume_transmittance(shadow_ray, limit, cfg, rng);
    }
    return trans;
}

inline Vec eval_volume_nee(Vec p, Vec dir_in, float g, const Balls& balls, int stage,
                           const ExtrasConfig& cfg, Rng& rng, bool can_continue) noexcept {
    Vec acc = {};
    // 1) Overhead rectangular area lamp (exists only in stage 2; downward normal (0,-1,0) => cos_l = +wi.y)
    if (stage == 2 && (cfg.light_mask & 2) && cfg.hdr_env == 0 && cfg.mis_ablate != 1) {
        const float lx = (2.f * rng.next() - 1.f) * acg_scene_detail::light_hx;
        const float lz = acg_scene_detail::light_z + (2.f * rng.next() - 1.f) * acg_scene_detail::light_hz;
        const Vec q = {lx, acg_scene_detail::light_y, lz};
        const Vec delta = q - p;
        const float d2 = acg_scene_detail::dot(delta, delta);
        if (d2 > 1e-8f) {
            const float dist = std::sqrt(d2);
            const Vec wi = delta * (1.f / dist);
            const float cos_l = wi.y;
            if (cos_l > 1e-6f) {
                const float vis = visibility_extras(p, q, balls, stage, cfg, rng, false);
                if (vis > 0.f) {
                    const float area = 4.f * acg_scene_detail::light_hx * acg_scene_detail::light_hz;
                    const float lp = d2 / (cos_l * area);
                    const float ph = hg_phase(acg_scene_detail::dot(dir_in, wi), g);
                    const float w_mis = (can_continue && cfg.mis_ablate == 0) ? power_mis(lp, ph) : 1.f;
                    acc = acc + acg_scene_detail::emission() * (vis * ph * w_mis / lp);
                }
            }
        }
    }
    // 2) Point fill light (matches scene.h stage intensities exactly)
    if ((cfg.light_mask & 1) && cfg.hdr_env == 0 && cfg.mis_ablate != 1) {
        const Vec q = acg_scene_detail::point_light_position;
        const Vec delta = q - p;
        const float d2 = acg_scene_detail::dot(delta, delta);
        if (d2 > 1e-8f) {
            const Vec wi = delta * (1.f / std::sqrt(d2));
            const float vis = visibility_extras(p, q, balls, stage, cfg, rng, false);
            if (vis > 0.f) {
                const Vec I = (stage == 2) ? Vec{0.36f, 0.326f, 0.304f} : Vec{8.05f, 7.35f, 6.37f};
                const float ph = hg_phase(acg_scene_detail::dot(dir_in, wi), g);
                acc = acc + I * (vis * ph / d2);
            }
        }
    }
    // 3) HDR environment direct light in volume (respects mis_ablate & can_continue)
    if (cfg.hdr_env == 1 && cfg.mis_ablate != 1) {
        Vec env_rad{};
        float env_pdf = 0.f;
        const Vec wi = shared_hdr_env().sample(rng.next(), rng.next(), env_rad, env_pdf);
        if (env_pdf > 1e-6f) {
            const float vis = visibility_extras(p, wi, balls, stage, cfg, rng, true);
            if (vis > 0.f) {
                const float ph = hg_phase(acg_scene_detail::dot(dir_in, wi), g);
                const float w_mis = (can_continue && cfg.mis_ablate == 0) ? power_mis(env_pdf, ph) : 1.f;
                acc = acc + env_rad * (vis * ph * w_mis / env_pdf);
            }
        }
    }
    return acc;
}

struct ToonGBuf {
    Vec albedo{};
    Vec normal{};
    float depth = 1e6f;
    float spec_peak = 0.f;
    int obj_id = -1;
};

inline float compute_toon_spec_peak(Vec p, Vec n, Vec wo, int stage, const ExtrasConfig& cfg) noexcept {
    Vec key_dir{};
    if (cfg.hdr_env > 0) {
        key_dir = acg_scene_detail::unit({-0.56f, 0.54f, -0.63f});
    } else if (stage == 2 && (cfg.light_mask & 2)) {
        const Vec lamp_center = {0.f, acg_scene_detail::light_y, acg_scene_detail::light_z};
        key_dir = acg_scene_detail::unit(lamp_center - p);
    } else {
        key_dir = acg_scene_detail::unit(acg_scene_detail::point_light_position - p);
    }
    if (acg_scene_detail::dot(n, key_dir) <= 0.f) return 0.f;
    const Vec h_raw = wo + key_dir;
    const float h2 = acg_scene_detail::dot(h_raw, h_raw);
    if (!(h2 > 1e-12f)) return 0.f;
    const Vec h_v = h_raw * (1.f / std::sqrt(h2));
    const float spec_align = std::max(0.f, acg_scene_detail::dot(n, h_v));
    return std::pow(spec_align, 28.f);
}

inline ToonGBuf capture_toon_gbuf(Ray ray, const Balls& balls, int stage, float pitch,
                                  float pixel_angle, const ExtrasConfig& cfg, Rng& rng) noexcept {
    ToonGBuf gb{};
    Hit hit{};
    bool escaped_sky = false;
    if (!intersect_scene_extras(ray, balls, stage, cfg, rng, hit, escaped_sky)) {
        return gb;
    }
    const Vec p = ray.o + ray.d * hit.t;
    const Vec wo = -ray.d;
    const float ndo = acg_scene_detail::dot(wo, hit.normal);
    const bool front = ndo > 0.f;
    const Vec geometric = front ? hit.normal : -hit.normal;

    if (hit.mat == Surface::Lamp) {
        return gb;
    }
    if (stage == 2 && hit.mat == Surface::Ball && acg_scene_detail::is_glass_ball(hit.id)) {
        gb.albedo = (hit.id == acg_scene_detail::amber_ball_slot)
            ? Vec{0.86f, 0.56f, 0.16f}
            : Vec{0.72f, 0.85f, 0.90f};
        gb.normal = geometric;
        gb.depth = hit.t;
        gb.obj_id = 100 + hit.id;
        gb.spec_peak = compute_toon_spec_peak(p, geometric, wo, stage, cfg);
        return gb;
    }
    if (stage == 2 && cfg.sss > 0 && hit.mat == Surface::Ball) {
        const SssProfile prof = sss_profile_for_ball(hit.id, cfg.sss);
        if (prof.enabled && front) {
            gb.albedo = prof.albedo;
            gb.normal = geometric;
            gb.depth = hit.t;
            gb.obj_id = 100 + hit.id;
            gb.spec_peak = compute_toon_spec_peak(p, geometric, wo, stage, cfg);
            return gb;
        }
    }

    const float base_fp = (pixel_angle > 0.f) ? (hit.t * pixel_angle) : (0.5f * pitch);
    const float footprint = base_fp / std::max(0.06f, std::fabs(ndo));
    const float ball_fp = (hit.mat == Surface::Ball) ? std::min(0.30f, footprint / acg_scene_detail::radius) : 0.f;

    Material m = acg_scene_detail::material(hit, p, balls, 0.f, stage, footprint, ball_fp);
    if ((cfg.mipmap > 0 || cfg.mipmap_l0 > 0) && (hit.mat == Surface::Felt || hit.mat == Surface::Floor)) {
        const float tile_m = (hit.mat == Surface::Felt) ? 0.36f : 0.72f;
        const float u = p.x / tile_m;
        const float v = p.z / tile_m;
        m.diffuse = cfg.mipmap_l0
            ? shared_mipmap().sample_level0_nearest(u, v)
            : shared_mipmap().sample_trilinear(u, v, footprint, tile_m, nullptr);
    }

    const Vec n = cfg.flat_surfaces
        ? geometric
        : acg_scene_detail::relief_normal(geometric, wo, m.gradient, front);

    gb.albedo = (luma(m.diffuse) > 1e-4f) ? m.diffuse : m.f0;
    gb.normal = geometric;
    gb.depth = hit.t;
    gb.obj_id = (hit.mat == Surface::Ball) ? (100 + hit.id) : static_cast<int>(hit.mat);
    if (m.rough < 0.45f) {
        gb.spec_peak = compute_toon_spec_peak(p, n, wo, stage, cfg);
    }
    return gb;
}

inline Vec trace_extended(Ray ray, const Balls& balls, int stage, float pitch, float pixel_angle,
                          const ExtrasConfig& cfg, Rng& rng, int sample_idx, int total_spp,
                          ToonGBuf* out_toon = nullptr) noexcept {
    Vec out = {};
    Vec beta = {1.f, 1.f, 1.f};
    int medium = -1;            // -1 = air, >=0 = inside glass ball slot
    bool delta_bounce = true;   // true on primary ray or after specular/glass/SSS boundary
    float prev_bsdf_pdf = 0.f;
    float active_lambda = 0.f;  // 0 = polychromatic; >0 = locked dispersive wavelength (nm)
    float path_dist = 0.f;      // cumulative ray propagation distance for mipmap footprint
    bool recorded_toon = false;

    constexpr int kMaxBounces = 10;
    for (int depth = 0; depth < kMaxBounces; ++depth) {
        const bool can_continue = (depth + 1 < kMaxBounces);
        Hit hit{};
        bool escaped_sky = false;
        const bool found = intersect_scene_extras(ray, balls, stage, cfg, rng, hit, escaped_sky);

        // Participating medium free-flight sampling (only when ray is in air, not inside glass)
        if (medium < 0 && (cfg.vol_homo || cfg.vol_inhomo)) {
            const float t_limit = found ? hit.t : acg_scene_detail::far_t;
            float t_scat = 0.f, vol_albedo = 1.f, vol_g = 0.f;
            if (sample_volume_scatter(ray, t_limit, cfg, rng, t_scat, vol_albedo, vol_g)) {
                path_dist += t_scat;
                const Vec p_vol = ray.o + ray.d * t_scat;
                const Vec old_d = ray.d;
                beta = beta * vol_albedo;
                out = out + beta * eval_volume_nee(p_vol, old_d, vol_g, balls, stage, cfg, rng, can_continue);
                if (!can_continue) break;
                const Vec new_d = sample_hg(old_d, vol_g, rng);
                ray = {p_vol, new_d};
                delta_bounce = false;
                prev_bsdf_pdf = hg_phase(acg_scene_detail::dot(old_d, new_d), vol_g);
                if (depth >= 3) {
                    const float surv = clampf(acg_scene_detail::peak(beta), 0.05f, 0.95f);
                    if (rng.next() >= surv) break;
                    beta = beta * (1.f / surv);
                }
                continue;
            }
        }

        if (!found) {
            if (escaped_sky && cfg.hdr_env > 0) {
                const Vec env_rad = shared_hdr_env().eval(ray.d);
                if (delta_bounce || cfg.hdr_env == 2 || cfg.mis_ablate == 1) {
                    out = out + beta * env_rad;
                } else if (cfg.mis_ablate == 0) {
                    const float env_pdf = shared_hdr_env().pdf(ray.d);
                    const float w_mis = power_mis(prev_bsdf_pdf, env_pdf);
                    out = out + beta * env_rad * w_mis;
                }
            }
            break;
        }
        path_dist += hit.t;

        // Apply Beer-Lambert attenuation inside glass ball
        if (medium >= 0) {
            beta = beta * acg_scene_detail::glass_attenuation(medium, hit.t);
        }

        const Vec p = ray.o + ray.d * hit.t;
        const Vec wo = -ray.d;
        const float ndo = acg_scene_detail::dot(wo, hit.normal);
        const bool front = ndo > 0.f;
        const Vec geometric = front ? hit.normal : -hit.normal;

        // Direct hit on rectangular area lamp (only present in stage 2)
        if (hit.mat == Surface::Lamp) {
            if (stage == 2 && front && (cfg.light_mask & 2) && cfg.hdr_env == 0) {
                if (delta_bounce || cfg.mis_ablate == 1) {
                    out = out + beta * acg_scene_detail::emission();
                } else if (cfg.mis_ablate == 0 && std::fabs(ndo) > 1e-6f) {
                    const float area = 4.f * acg_scene_detail::light_hx * acg_scene_detail::light_hz;
                    const float light_pdf = (hit.t * hit.t) / (std::fabs(ndo) * area);
                    out = out + beta * acg_scene_detail::emission() * power_mis(prev_bsdf_pdf, light_pdf);
                }
            }
            break;
        }

        // Glass balls (#6 clear, #9 amber) with optional Cauchy chromatic dispersion
        if (stage == 2 && hit.mat == Surface::Ball && acg_scene_detail::is_glass_ball(hit.id)) {
            if (out_toon && depth == 0 && !recorded_toon) {
                out_toon->albedo = (hit.id == acg_scene_detail::amber_ball_slot)
                    ? Vec{0.86f, 0.56f, 0.16f}
                    : Vec{0.72f, 0.85f, 0.90f};
                out_toon->normal = geometric;
                out_toon->depth = hit.t;
                out_toon->obj_id = 100 + hit.id;
                out_toon->spec_peak = compute_toon_spec_peak(p, geometric, wo, stage, cfg);
                recorded_toon = true;
            }
            if (cfg.no_refract) {
                const Vec wi = acg_scene_detail::unit(ray.d - geometric * (2.f * acg_scene_detail::dot(ray.d, geometric)));
                ray = {p + geometric * acg_scene_detail::eps, wi};
                delta_bounce = true;
                continue;
            }
            float ior = acg_scene_detail::glass_ior(hit.id);
            if (cfg.dispersion) {
                if (active_lambda <= 0.f) {
                    // Stratified wavelength sampling across [380, 700] nm (applied once per dispersive path)
                    const float u_lam = (float(sample_idx) + rng.next()) / float(std::max(1, total_spp));
                    active_lambda = SpectralRgbTable::kLamMin +
                                    clampf(u_lam, 0.f, 0.999999f) * (SpectralRgbTable::kLamMax - SpectralRgbTable::kLamMin);
                    beta = beta * shared_spectral_table().eval(active_lambda);
                }
                ior = cauchy_ior(hit.id, active_lambda);
            }
            Vec wi{};
            float w = 1.f;
            const bool transmit = acg_scene_detail::glass_bounce(ray.d, geometric, front, ior, rng.next(), wi, w);
            if (transmit) {
                medium = front ? hit.id : -1;
                beta = beta * w;
            }
            ray = {p + geometric * (acg_scene_detail::dot(wi, geometric) > 0.f ? acg_scene_detail::eps : -acg_scene_detail::eps), wi};
            delta_bounce = true;
            continue;
        }

        // Random-Walk Volumetric Subsurface Scattering balls (#0, #14, #1, #7) with direct exit NEE + MIS
        if (stage == 2 && cfg.sss > 0 && hit.mat == Surface::Ball) {
            const SssProfile prof = sss_profile_for_ball(hit.id, cfg.sss);
            if (prof.enabled && front) {
                if (out_toon && depth == 0 && !recorded_toon) {
                    out_toon->albedo = prof.albedo;
                    out_toon->normal = geometric;
                    out_toon->depth = hit.t;
                    out_toon->obj_id = 100 + hit.id;
                    out_toon->spec_peak = compute_toon_spec_peak(p, geometric, wo, stage, cfg);
                    recorded_toon = true;
                }
                const auto optics = acg_scene_detail::glass_interface(ray.d, geometric, true, prof.ior);
                if (rng.next() < optics.reflectance) {
                    const Vec wi = acg_scene_detail::unit(ray.d + geometric * (2.f * optics.incident_cosine));
                    ray = {p + geometric * acg_scene_detail::eps, wi};
                    delta_bounce = true;
                    continue;
                }
                // Enter sphere and run unbiased 3D random walk; exit via rough/diffuse cosine interface with direct NEE + MIS
                const Vec wi_in = acg_scene_detail::glass_transmission_direction(ray.d, geometric, optics);
                Vec exit_p{}, exit_n{};
                float walk_dist = 0.f;
                if (!random_walk_sss_exit(p - geometric * acg_scene_detail::eps, wi_in, hit.id, balls, prof, rng, beta,
                                          exit_p, exit_n, walk_dist)) {
                    break;
                }
                beta = finite_nonneg(beta);
                path_dist += walk_dist;
                if (!(acg_scene_detail::peak(beta) > 0.f)) break;

                // Direct NEE at subsurface exit (Lambertian cosine transmission: f_exit = 1/pi, pdf_exit = cos(theta)/pi)
                if (cfg.hdr_env == 1 && cfg.mis_ablate != 1) {
                    Vec env_rad{};
                    float env_pdf = 0.f;
                    const Vec wi = shared_hdr_env().sample(rng.next(), rng.next(), env_rad, env_pdf);
                    const float cn = acg_scene_detail::dot(exit_n, wi);
                    if (env_pdf > 1e-6f && cn > 0.f) {
                        const float vis = visibility_extras(exit_p, wi, balls, stage, cfg, rng, true);
                        if (vis > 0.f) {
                            const float w_mis = (can_continue && cfg.mis_ablate == 0) ? power_mis(env_pdf, cn * kInvPi) : 1.f;
                            out = out + beta * env_rad * (kInvPi * vis * cn * w_mis / env_pdf);
                        }
                    }
                } else if (cfg.hdr_env == 0) {
                    if (stage == 2 && (cfg.light_mask & 2) && cfg.mis_ablate != 1) {
                        const float lx = (2.f * rng.next() - 1.f) * acg_scene_detail::light_hx;
                        const float lz = acg_scene_detail::light_z + (2.f * rng.next() - 1.f) * acg_scene_detail::light_hz;
                        const Vec q = {lx, acg_scene_detail::light_y, lz};
                        const Vec delta = q - exit_p;
                        const float d2 = acg_scene_detail::dot(delta, delta);
                        if (d2 > 1e-8f) {
                            const Vec wi = delta * (1.f / std::sqrt(d2));
                            const float cn = acg_scene_detail::dot(exit_n, wi);
                            const float cl = wi.y;
                            if (cn > 0.f && cl > 1e-6f) {
                                const float vis = visibility_extras(exit_p, q, balls, stage, cfg, rng, false);
                                if (vis > 0.f) {
                                    const float area = 4.f * acg_scene_detail::light_hx * acg_scene_detail::light_hz;
                                    const float lp = d2 / (cl * area);
                                    const float w_mis = (can_continue && cfg.mis_ablate == 0) ? power_mis(lp, cn * kInvPi) : 1.f;
                                    out = out + beta * acg_scene_detail::emission() * (kInvPi * vis * cn * w_mis / lp);
                                }
                            }
                        }
                    }
                    if ((cfg.light_mask & 1) && cfg.mis_ablate != 1) {
                        const Vec q = acg_scene_detail::point_light_position;
                        const Vec delta = q - exit_p;
                        const float d2 = acg_scene_detail::dot(delta, delta);
                        if (d2 > 1e-8f) {
                            const Vec wi = delta * (1.f / std::sqrt(d2));
                            const float cn = acg_scene_detail::dot(exit_n, wi);
                            if (cn > 0.f) {
                                const float vis = visibility_extras(exit_p, q, balls, stage, cfg, rng, false);
                                if (vis > 0.f) {
                                    const Vec I = (stage == 2) ? Vec{0.36f, 0.326f, 0.304f} : Vec{8.05f, 7.35f, 6.37f};
                                    out = out + beta * I * (kInvPi * vis * cn / d2);
                                }
                            }
                        }
                    }
                }

                if (!can_continue) break;

                // Cosine-weighted hemisphere continuation around exit_n (f_exit * cn / pdf_exit == 1)
                const Frame fr = make_frame(exit_n);
                const float u1 = clampf(rng.next(), 1e-6f, 1.f - 1e-6f);
                const float phi = 2.f * kPi * rng.next();
                const float r_c = std::sqrt(u1);
                const float z_c = std::sqrt(std::max(0.f, 1.f - u1));
                const Vec wi = acg_scene_detail::unit(fr.x * (r_c * std::cos(phi)) +
                                                      fr.y * (r_c * std::sin(phi)) +
                                                      fr.z * z_c);
                const float cn = acg_scene_detail::dot(exit_n, wi);
                if (!(cn > 0.f)) break;
                prev_bsdf_pdf = cn * kInvPi;
                delta_bounce = false;
                ray = {exit_p, wi};

                if (depth >= 3) {
                    const float surv = clampf(acg_scene_detail::peak(beta), 0.05f, 0.95f);
                    if (rng.next() >= surv) break;
                    beta = beta * (1.f / surv);
                }
                continue;
            }
        }

        // Compute propagated world-space pixel footprint for texture prefiltering / adaptive mipmap
        const float base_fp = (pixel_angle > 0.f) ? (path_dist * pixel_angle) : (0.5f * pitch);
        const float footprint = base_fp / std::max(0.06f, std::fabs(ndo));
        const float ball_fp = (hit.mat == Surface::Ball) ? std::min(0.30f, footprint / acg_scene_detail::radius) : 0.f;

        Material m = acg_scene_detail::material(hit, p, balls, 0.f, stage, footprint, ball_fp);

        // Adaptive Mipmap Pyramid override on Felt & Floor
        if ((cfg.mipmap > 0 || cfg.mipmap_l0 > 0) && (hit.mat == Surface::Felt || hit.mat == Surface::Floor)) {
            const float tile_m = (hit.mat == Surface::Felt) ? 0.36f : 0.72f;
            const float u = p.x / tile_m;
            const float v = p.z / tile_m;
            float lod = 0.f;
            Vec tex_c{};
            if (cfg.mipmap_l0) {
                tex_c = shared_mipmap().sample_level0_nearest(u, v);
            } else {
                tex_c = shared_mipmap().sample_trilinear(u, v, footprint, tile_m, &lod);
            }
            if (cfg.mipmap == 2 && depth == 0) {
                return lod_heatmap_color(lod);
            }
            m.diffuse = tex_c;
        }

        const Vec n = cfg.flat_surfaces
            ? geometric
            : acg_scene_detail::relief_normal(geometric, wo, m.gradient, front);

        if (out_toon && depth == 0 && !recorded_toon) {
            out_toon->albedo = (luma(m.diffuse) > 1e-4f) ? m.diffuse : m.f0;
            out_toon->normal = geometric;
            out_toon->depth = hit.t;
            out_toon->obj_id = (hit.mat == Surface::Ball) ? (100 + hit.id) : static_cast<int>(hit.mat);
            // Deterministic cel specular peak from primary key light direction (noise-free across all modes)
            if (m.rough < 0.45f) {
                out_toon->spec_peak = compute_toon_spec_peak(p, n, wo, stage, cfg);
            }
            recorded_toon = true;
        }

        const bool use_principled = (cfg.principled != 0);
        const PrincipledMat pm = use_principled ? make_principled_material(hit, m, stage) : PrincipledMat{};
        const BrdfView view = use_principled ? BrdfView{} : acg_scene_detail::prepare_brdf_view(m, n, wo);

        auto eval_bsdf = [&](Vec wi) -> BrdfEval {
            const float cn = acg_scene_detail::dot(n, wi);
            if (!(cn > 0.f && acg_scene_detail::dot(wi, geometric) > 0.f)) return {{}, 0.f};
            if (use_principled) return principled_eval(pm, n, wo, wi);
            return acg_scene_detail::brdf_eval(m, n, wo, wi, cn, view);
        };

        const Vec next_origin = p + geometric * acg_scene_detail::eps;

        // Direct Lighting (NEE) — evaluated consistently from next_origin with exact can_continue MIS
        if (cfg.hdr_env == 1 && cfg.mis_ablate != 1) {
            Vec env_rad{};
            float env_pdf = 0.f;
            const Vec wi = shared_hdr_env().sample(rng.next(), rng.next(), env_rad, env_pdf);
            const float cn = acg_scene_detail::dot(n, wi);
            if (env_pdf > 1e-6f && cn > 0.f && acg_scene_detail::dot(wi, geometric) > 0.f) {
                const BrdfEval ev = eval_bsdf(wi);
                if (ev.pdf > 0.f) {
                    const float vis = visibility_extras(next_origin, wi, balls, stage, cfg, rng, true);
                    if (vis > 0.f) {
                        const float w_mis = (can_continue && cfg.mis_ablate == 0) ? power_mis(env_pdf, ev.pdf) : 1.f;
                        out = out + beta * ev.f * env_rad * (vis * cn * w_mis / env_pdf);
                    }
                }
            }
        } else if (cfg.hdr_env == 0) {
            // 1) Rectangular Area Light NEE (stage 2 only; downward normal (0,-1,0) => cl = +wi.y)
            if (stage == 2 && (cfg.light_mask & 2) && cfg.mis_ablate != 1) {
                const float lx = (2.f * rng.next() - 1.f) * acg_scene_detail::light_hx;
                const float lz = acg_scene_detail::light_z + (2.f * rng.next() - 1.f) * acg_scene_detail::light_hz;
                const Vec q = {lx, acg_scene_detail::light_y, lz};
                const Vec delta = q - next_origin;
                const float d2 = acg_scene_detail::dot(delta, delta);
                if (d2 > 1e-8f) {
                    const Vec wi = delta * (1.f / std::sqrt(d2));
                    const float cn = acg_scene_detail::dot(n, wi);
                    const float cl = wi.y;
                    if (cn > 0.f && cl > 1e-6f && acg_scene_detail::dot(wi, geometric) > 0.f) {
                        const BrdfEval ev = eval_bsdf(wi);
                        if (ev.pdf > 0.f) {
                            const float vis = visibility_extras(next_origin, q, balls, stage, cfg, rng, false);
                            if (vis > 0.f) {
                                const float area = 4.f * acg_scene_detail::light_hx * acg_scene_detail::light_hz;
                                const float lp = d2 / (cl * area);
                                const float w_mis = (can_continue && cfg.mis_ablate == 0) ? power_mis(lp, ev.pdf) : 1.f;
                                out = out + beta * ev.f * acg_scene_detail::emission() * (vis * cn * w_mis / lp);
                            }
                        }
                    }
                }
            }
            // 2) Point Fill Light NEE (matches scene.h stage intensities exactly)
            if ((cfg.light_mask & 1) && cfg.mis_ablate != 1) {
                const Vec q = acg_scene_detail::point_light_position;
                const Vec delta = q - next_origin;
                const float d2 = acg_scene_detail::dot(delta, delta);
                if (d2 > 1e-8f) {
                    const Vec wi = delta * (1.f / std::sqrt(d2));
                    const float cn = acg_scene_detail::dot(n, wi);
                    if (cn > 0.f && acg_scene_detail::dot(wi, geometric) > 0.f) {
                        const BrdfEval ev = eval_bsdf(wi);
                        const float vis = visibility_extras(next_origin, q, balls, stage, cfg, rng, false);
                        if (vis > 0.f) {
                            const Vec I = (stage == 2) ? Vec{0.36f, 0.326f, 0.304f} : Vec{8.05f, 7.35f, 6.37f};
                            out = out + beta * ev.f * I * (vis * cn / d2);
                        }
                    }
                }
            }
        }

        if (!can_continue) break;

        // Sample next bounce direction via BSDF
        const Vec wi = use_principled
            ? principled_sample(pm, n, wo, rng)
            : acg_scene_detail::sample_direction(n, wo, m.rough, view.specular_probability, rng);
        const float cn = acg_scene_detail::dot(n, wi);
        if (!(cn > 0.f && acg_scene_detail::dot(wi, geometric) > 0.f)) break;
        const BrdfEval ev = eval_bsdf(wi);
        if (!(ev.pdf > 0.f && std::isfinite(ev.pdf))) break;
        beta = finite_nonneg(beta * ev.f * (cn / ev.pdf));
        prev_bsdf_pdf = ev.pdf;
        delta_bounce = false;
        ray = {next_origin, wi};

        // Russian Roulette
        if (depth >= 3) {
            const float surv = clampf(acg_scene_detail::peak(beta), 0.05f, 0.95f);
            if (rng.next() >= surv) break;
            beta = beta * (1.f / surv);
        }
    }
    return finite_nonneg(out);
}

// ============================================================================
// 9. Cartoon / Cel-Shading Post-Processor (Cel Bands + 3x3 Sobel Ink Outlines)
// ============================================================================

inline void apply_toon_stylization(int w, int h, const std::vector<Vec>& linear_rgb,
                                   const std::vector<ToonGBuf>& gbuf,
                                   std::vector<Vec>& out_rgb) {
    if (w <= 0 || h <= 0) { out_rgb.clear(); return; }
    const size_t total = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (linear_rgb.size() < total || gbuf.size() < total) { out_rgb.clear(); return; }
    out_rgb.resize(total);
    auto idx = [w, h](int x, int y) {
        const int cx = x < 0 ? 0 : (x >= w ? w - 1 : x);
        const int cy = y < 0 ? 0 : (y >= h ? h - 1 : y);
        return static_cast<size_t>(cy) * static_cast<size_t>(w) + static_cast<size_t>(cx);
    };

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = idx(x, y);
            const Vec rad = linear_rgb[i];
            const ToonGBuf& g = gbuf[i];
            if (g.obj_id < 0) {
                out_rgb[i] = rad;
                continue;
            }
            // 1) Quantize shading irradiance into 4 clean cel bands with anti-aliased transitions
            const float alb_l = std::max(0.025f, luma(g.albedo));
            const float illum = luma(rad) / alb_l;
            float q_illum = 0.28f;
            q_illum += 0.30f * smoothstep(0.32f, 0.38f, illum);
            q_illum += 0.38f * smoothstep(0.74f, 0.82f, illum);
            q_illum += 0.36f * smoothstep(1.32f, 1.44f, illum);
            Vec base = g.albedo;
            const float avg_c = (base.x + base.y + base.z) * (1.f / 3.f);
            base = finite_nonneg(mix_vec({avg_c, avg_c, avg_c}, base, 1.25f));
            Vec cel = base * q_illum;
            if (g.spec_peak > 0.35f) {
                const float glint = smoothstep(0.35f, 0.42f, g.spec_peak);
                cel = cel + Vec{1.15f, 1.12f, 1.05f} * glint;
            }
            // 2) Full 3x3 Sobel edge detector on Object ID, Normal, and relative Depth (border-clamped)
            float edge = 0.f;
            bool id_edge = false;
            constexpr float kx[3][3] = {{-1.f, 0.f, 1.f}, {-2.f, 0.f, 2.f}, {-1.f, 0.f, 1.f}};
            constexpr float ky[3][3] = {{-1.f, -2.f, -1.f}, {0.f, 0.f, 0.f}, {1.f, 2.f, 1.f}};
            Vec nx_g{}, ny_g{};
            float zx_g = 0.f, zy_g = 0.f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const ToonGBuf& nb = gbuf[idx(x + dx, y + dy)];
                    if ((dx == 0 || dy == 0) && nb.obj_id != g.obj_id) id_edge = true;
                    const bool nb_sky = (nb.obj_id < 0 || nb.depth > 1e4f);
                    const Vec nb_n = nb_sky ? g.normal : nb.normal;
                    const float nb_z = nb_sky ? g.depth : nb.depth;
                    const float wx = kx[dy + 1][dx + 1];
                    const float wy = ky[dy + 1][dx + 1];
                    nx_g = nx_g + nb_n * wx;
                    ny_g = ny_g + nb_n * wy;
                    zx_g += nb_z * wx;
                    zy_g += nb_z * wy;
                }
            }
            if (id_edge) {
                edge = 1.f;
            } else {
                const float n_mag = std::sqrt(acg_scene_detail::dot(nx_g, nx_g) + acg_scene_detail::dot(ny_g, ny_g)) * 0.25f;
                const float z_mag = std::sqrt(zx_g * zx_g + zy_g * zy_g) / std::max(0.15f, 4.f * g.depth);
                edge = smoothstep(0.32f, 0.65f, n_mag + 3.0f * z_mag);
            }
            const Vec ink = {0.025f, 0.022f, 0.032f};
            out_rgb[i] = mix_vec(cel, ink, clampf(edge, 0.f, 1.f));
        }
    }
}

} // namespace acg_extras

#endif // ACG_TOPIC1_EXTRAS_H_INCLUDED

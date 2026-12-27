#ifndef ACG_CAUSTIC_CUDA_CUH_INCLUDED
#define ACG_CAUSTIC_CUDA_CUH_INCLUDED

// Physically-based GPU + CPU-testable Planar Caustic Photon Map for refractive glass spheres.
//
// Each frame traces flux-weighted photons from all active area emitters (overhead rectangular
// area lamp + physical emissive cylindrical rail edge lamps when enabled) strictly within the
// exact subtended cone of each on-table glass sphere, refracts through the sphere with exact
// Fresnel transmittance and Beer-Lambert absorption (up to 4 internal segments, flux conserved),
// checks scene occlusion, and deposits irradiance onto a 1024x512 table-UV map (6 MB/buffer,
// 12 MB total, fits in H100 L2). A single 5-tap separable binomial pass smooths density without
// temporal lag, and a lightweight additive pass shades Felt pixels with E_caustic * diffuse*(1-f0)/pi.

#include "scene.h"
#include "svgf.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef __CUDACC__
#  include <cuda_runtime.h>
#endif

namespace acg_caustic {

static constexpr int kMapW = 1024;
static constexpr int kMapH = 512;
static constexpr int kMapPixels = kMapW * kMapH;
static constexpr int kMaxEntries = 64; // up to (4 glass + 5 conductor) balls x 5 lights

ACG_HD constexpr bool is_conductor_finish_num(int num) {
    return num == 2 || num == 3 || num == 10 || num == 11 || num == 15;
}

struct CausticEntry {
    int glass_slot = -1;
    int light_id = 0;   // 0 = overhead area lamp, 1..4 = physical edge cylinder 0..3
    float prob = 0.f;
    float cdf = 0.f;
    int entry_kind = 0; // 0 = refractive glass sphere, 1 = reflective metallic conductor sphere
};

struct alignas(16) CausticParams {
    float* map_rgb = nullptr;       // kMapW * kMapH * 3 FP32 irradiance (W/m^2)
    float* tmp_rgb = nullptr;       // kMapW * kMapH * 3 scratch for separable blur
    const acg_scene_detail::Balls* balls = nullptr;
    int num_entries = 0;
    int num_photons = 262144;
    std::uint32_t seed = 0x51a7c31du;
    float inv_texel_area = 0.f;
    int secondary_mode = 0;
    float ball_time = 0.f;
    CausticEntry entries[kMaxEntries]{};
};

// Build exact flux-weighted discrete CDF over (glass/conductor ball, emitter) pairs on host.
inline CausticParams build_caustic_params(
    float* d_map_rgb,
    float* d_tmp_rgb,
    const acg_scene_detail::Balls* d_balls,
    const acg_scene_detail::Balls& h_balls,
    int num_photons,
    std::uint32_t seed,
    int secondary_mode = 0,
    float ball_time = 0.f) {
    using namespace acg_scene_detail;
    CausticParams p{};
    p.map_rgb = d_map_rgb;
    p.tmp_rgb = d_tmp_rgb;
    p.balls = d_balls;
    p.num_photons = (num_photons > 0) ? num_photons : 262144;
    p.seed = seed;
    p.secondary_mode = secondary_mode;
    p.ball_time = ball_time;
    const float span_x = 2.f * table_nose_x;
    const float span_z = 2.f * table_nose_z;
    const float tex_area = (span_x / static_cast<float>(kMapW)) * (span_z / static_cast<float>(kMapH));
    p.inv_texel_area = 1.f / tex_area;

    float weights[kMaxEntries]{};
    int cnt = 0;
    const Vec lamp_c = {0.f, light_y, light_z};
    const Vec lamp_rad = emission();
    const float lamp_lum = 0.2126f * lamp_rad.x + 0.7152f * lamp_rad.y + 0.0722f * lamp_rad.z;

    auto add_sphere_entries = [&](int slot, int kind, float flux_mult) {
        const Vec gc = h_balls.c[slot];
        const float gr = ball_surface_radius(slot, 2);
        // Only emit caustics for spheres resting on/above the playing surface.
        if (!(gc.y > 0.f && fabsf(gc.x) <= table_nose_x + gr && fabsf(gc.z) <= table_nose_z + gr))
            return;
        // Light 0: overhead rectangular area lamp
        {
            const Vec d = gc - lamp_c;
            const float d2 = dot(d, d);
            const float dy = lamp_c.y - gc.y;
            if (dy > gr && d2 > gr * gr && lamp_lum > 0.f) {
                const float cos_l = dy / sqrtf(d2);
                const float omega_s = pi * gr * gr / d2;
                const float w = flux_mult * lamp_lum * light_area * cos_l * omega_s;
                if (w > 1e-8f && cnt < kMaxEntries) {
                    p.entries[cnt] = {slot, 0, w, 0.f, kind};
                    weights[cnt] = w;
                    ++cnt;
                }
            }
        }
        // Lights 1..4: physical emissive edge cylinders
        if constexpr (phys_edge_lights_enabled) {
            const Vec er = edge_lamp_radiance();
            const float elum = 0.2126f * er.x + 0.7152f * er.y + 0.0722f * er.z;
            if (elum > 0.f) {
                for (int e = 0; e < 4; ++e) {
                    const bool along_z = (e < 2);
                    const float hl = along_z ? edge_line_half_z : edge_line_half_x;
                    const Vec ec = along_z
                        ? Vec{(e == 0) ? rail_x : -rail_x, edge_light_y, clamp(gc.z, -hl, hl)}
                        : Vec{clamp(gc.x, -hl, hl), edge_light_y, (e == 2) ? rail_z : -rail_z};
                    const Vec d = gc - ec;
                    const float d2 = dot(d, d);
                    if (d2 > (gr + edge_lamp_r) * (gr + edge_lamp_r)) {
                        const float cyl_area = 2.f * pi * edge_lamp_r * (2.f * hl);
                        const float omega_s = pi * gr * gr / d2;
                        const float w = flux_mult * elum * (0.35f * cyl_area) * omega_s;
                        if (w > 1e-8f && cnt < kMaxEntries) {
                            p.entries[cnt] = {slot, 1 + e, w, 0.f, kind};
                            weights[cnt] = w;
                            ++cnt;
                        }
                    }
                }
            }
        }
    };

    for (int k = 0; k < kGlassSlotCount; ++k) {
        add_sphere_entries(glass_slot_at(k), 0, 1.f);
    }
    if (secondary_mode >= 2) {
        for (int s = 0; s < 16; ++s) {
            if (is_glass_ball(s)) continue;
            const int num = h_balls.from_snapshot ? s : number_for(s);
            if (!is_conductor_finish_num(num)) continue;
            add_sphere_entries(s, 1, 0.45f);
        }
    }

    float sum_w = 0.f;
    for (int i = 0; i < cnt; ++i) sum_w += weights[i];
    if (sum_w > 0.f) {
        float acc = 0.f;
        for (int i = 0; i < cnt; ++i) {
            p.entries[i].prob = weights[i] / sum_w;
            acc += p.entries[i].prob;
            p.entries[i].cdf = (i + 1 == cnt) ? 1.f : acc;
        }
        p.num_entries = cnt;
    }
    return p;
}

struct PhotonDeposit {
    bool valid = false;
    std::uint8_t entry_kind = 0u; // 0 = refractive glass, 1 = reflective metallic conductor
    float x = 0.f;
    float z = 0.f;
    Vec flux{}; // radiant flux (W) deposited on felt plane y=0
};

// Pure ACG_HD single-photon physically-based refractive caustic tracer (unit-testable on CPU).
// When secondary_mode >= 3 and out_refl_dep != nullptr, glass entries also emit the outer-Fresnel
// reflected caustic photon with full playable-Felt + balls + static-table occlusion verification.
ACG_HD inline PhotonDeposit trace_caustic_photon(
    int photon_idx,
    const CausticParams& p,
    const acg_scene_detail::Balls& balls,
    float override_ior = -1.f,
    bool ignore_absorption = false,
    PhotonDeposit* out_refl_dep = nullptr) {
    using namespace acg_scene_detail;
    PhotonDeposit dep{};
    if (out_refl_dep) *out_refl_dep = PhotonDeposit{};
#ifdef ACG_NO_REFRACTION
    (void)photon_idx; (void)p; (void)balls; (void)override_ior; (void)ignore_absorption;
    return dep;
#else
    if (p.num_entries <= 0 || p.num_photons <= 0 || photon_idx < 0 || photon_idx >= p.num_photons) return dep;

    // Stratified contiguous entry partition [ent_start, ent_start + ent_count):
    // gives each (ball, emitter) entry a contiguous 0..ent_count-1 QMC index p_in_entry,
    // exact warp coherence across entry_kind/light_id/glass_slot, and exact flux conservation.
    int prev_end = 0;
    int ei = p.num_entries - 1;
    int ent_start = 0;
    int ent_count = p.num_photons;
    for (int k = 0; k < p.num_entries; ++k) {
        int end_k = (k + 1 == p.num_entries)
            ? p.num_photons
            : static_cast<int>(p.entries[k].cdf * static_cast<float>(p.num_photons) + 0.5f);
        if (end_k < prev_end) end_k = prev_end;
        if (end_k > p.num_photons) end_k = p.num_photons;
        if (photon_idx < end_k) {
            ei = k;
            ent_start = prev_end;
            ent_count = end_k - prev_end;
            break;
        }
        prev_end = end_k;
    }
    const CausticEntry& ent = p.entries[ei];
    if (ent_count <= 0 || !(ent.prob > 0.f)) return dep;

    const std::uint32_t p_in_entry = static_cast<std::uint32_t>(photon_idx - ent_start);
    const std::uint32_t qmc_seed = hash32(
        p.seed ^
        (static_cast<std::uint32_t>(ent.glass_slot + 1) * 0x9e3779b9u) ^
        (static_cast<std::uint32_t>(ent.light_id + 1) * 0x85ebca6bu) ^
        (static_cast<std::uint32_t>(ent.entry_kind) * 0xc2b2ae35u));

    const int gslot = ent.glass_slot;
    if (gslot < 0 || gslot >= 16) return dep;
    const Vec gc = balls.c[gslot];
    const float gr = ball_surface_radius(gslot, 2);

    // 7D Owen-scrambled Sobol sequence on p_in_entry (native Joe-Kuo dims 0..6):
    // dims (0, 1) stratify emitter (u, v), dims (2, 3) stratify subtended sphere cone (u_c, u_p),
    // dims (4, 5) stratify conductor GGX VNDF, dims (4, 5, 6) stratify glass internal RR seg 0..2.
    static_assert(PrimaryDimensions >= 7, "Caustic QMC requires at least 7 native Sobol dimensions (0..6)");
    const float u_em = primary_sobol_owen(p_in_entry, 0, qmc_seed);
    const float v_em = primary_sobol_owen(p_in_entry, 1, qmc_seed);

    Vec q_l{}, n_l{}, L_e{};
    float p_area = 0.f;
    if (ent.light_id == 0) {
        q_l = {(2.f * u_em - 1.f) * light_hx, light_y, light_z + (2.f * v_em - 1.f) * light_hz};
        n_l = {0.f, -1.f, 0.f};
        L_e = emission();
        p_area = 1.f / light_area;
    } else {
        if constexpr (!phys_edge_lights_enabled) {
            return dep;
        } else {
            const int e = ent.light_id - 1;
            const bool along_z = (e < 2);
            const float hl = along_z ? edge_line_half_z : edge_line_half_x;
            const float ca = along_z ? ((e == 0) ? rail_x : -rail_x)
                                     : ((e == 2) ? rail_z : -rail_z);
            const float s = (2.f * u_em - 1.f) * hl;
            const float phi = (2.f * pi) * v_em;
            const SinCos sc = fast_sincos_rad(phi);
            if (along_z) {
                n_l = {sc.c, sc.s, 0.f};
                q_l = {ca + edge_lamp_r * sc.c, edge_light_y + edge_lamp_r * sc.s, s};
            } else {
                n_l = {0.f, sc.s, sc.c};
                q_l = {s, edge_light_y + edge_lamp_r * sc.s, ca + edge_lamp_r * sc.c};
            }
            L_e = edge_lamp_radiance();
            p_area = 1.f / (2.f * pi * edge_lamp_r * (2.f * hl));
        }
    }

    // Exact uniform cone sampling over the solid angle subtended by glass sphere gslot from q_l.
    const Vec to_c = gc - q_l;
    const float dc2 = dot(to_c, to_c);
    const float r2 = gr * gr;
    if (!(dc2 > r2 * 1.0001f)) return dep;
    const float inv_dc = 1.f / sqrtf(dc2);
    const Vec axis = to_c * inv_dc;
    const float sin2_max = r2 / dc2;
    const float cos_max = sqrtf(hi(0.f, 1.f - sin2_max));
    const float omega = 2.f * pi * (1.f - cos_max);
    if (!(omega > 1e-9f)) return dep;

    const float u_c = primary_sobol_owen(p_in_entry, 2, qmc_seed);
    const float u_p = primary_sobol_owen(p_in_entry, 3, qmc_seed);
    const float cos_t = 1.f - u_c * (1.f - cos_max);
    const float sin_t = sqrtf(hi(0.f, 1.f - cos_t * cos_t));
    const SinCos sc_p = fast_sincos_rad(2.f * pi * u_p);
    const Frame cone_f = frame(axis);
    const Vec dir_in = unit(world(cone_f, {sin_t * sc_p.c, sin_t * sc_p.s, cos_t}));

    const float cos_l = dot(n_l, dir_in);
    if (!(cos_l > 1e-5f)) return dep;

    // Intersect target glass sphere gslot.
    const Ray ray0{q_l + n_l * (2.f * eps), dir_in};
    float t_enter = 0.f;
    if (!sphere_t(ray0, gc, gr, eps, far_t, t_enter)) return dep;

    // Reject if another ball or table cushion blocks light before reaching glass sphere gslot.
    const Vec inv0 = invdir(ray0.d);
    const float lim0 = t_enter - 3.f * eps;
    if (lim0 > eps) {
        for (int s = 0; s < 16; ++s) {
            if (s == gslot || !(balls.c[s].y > -0.5f)) continue;
            float tb = 0.f;
            if (sphere_t(ray0, balls.c[s], ball_surface_radius(s, 2), eps, lim0, tb)) return dep;
        }
        if (visibility_with_inverse(ray0, inv0, lim0, balls, 2, false, false, false, true,
                                    (ent.light_id > 0) ? (ent.light_id - 1) : -1) <= 0.f)
            return dep;
    }

    // Photon radiant flux (W): L_e * cos_l * omega / (p_area * ent_count).
    // Flux is strictly conserved across refractive interfaces (no eta^2 radiance Jacobian!).
    const float flux_scale = (cos_l * omega) / (p_area * static_cast<float>(ent_count));
    Vec flux = L_e * flux_scale;

    const Vec p_in = ray0.o + ray0.d * t_enter;
    const Vec n_in = unit(p_in - gc);
    bool exited = false;
    Vec exit_org{}, exit_dir{};
    if (ent.entry_kind == 1) {
        // Reflective metallic conductor caustic photon (GGX microfacet + Veach adjoint correction).
        Hit bh{};
        bh.mat = Ball;
        bh.id = gslot;
        bh.normal = n_in;
        const Material m = material_ball(bh, balls, p.ball_time, 2, 0.01f);
        const Vec wi_light = -ray0.d;
        const float c_in_g = dot(n_in, wi_light);
        if (!(c_in_g > 1e-5f)) return dep;
        const Vec n_s = surface_relief_enabled ? relief_normal(n_in, wi_light, m.gradient, true) : n_in;
        const BrdfView view_in = prepare_brdf_view(m, n_s, wi_light);
        if (!(view_in.cosine > 1e-5f)) return dep;
        exit_dir = sample_direction_uv(
            n_s, wi_light, m.rough, 1.f, 0.f,
            primary_sobol_owen(p_in_entry, 4, qmc_seed),
            primary_sobol_owen(p_in_entry, 5, qmc_seed));
        const float c_out = dot(n_s, exit_dir);
        const float c_out_g = dot(n_in, exit_dir);
        if (!(c_out > 1e-5f && c_out_g > 1e-5f && exit_dir.y < -1e-4f)) return dep;
#ifndef ACG_NO_FAST_HOTPATH
        const BrdfEval ev = brdf_eval<true>(m, n_s, wi_light, exit_dir, c_out, view_in);
        const Vec f_brdf = ev.f;
        const float pdf_out = ev.pdf;
#else
        float pdf_out = 0.f;
        const Vec f_brdf = brdf(m, n_s, wi_light, exit_dir, c_out, view_in, pdf_out);
#endif
        if (!(pdf_out > 1e-6f)) return dep;
        const float adj = clamp((view_in.cosine * c_out_g) / hi(1e-4f, c_in_g * c_out), 0.f, 4.f);
        flux = flux * f_brdf * ((c_out / pdf_out) * adj);
        exit_org = p_in + n_in * (2.f * eps);
        exited = true;
    } else {
        const float ior = (override_ior > 0.f) ? override_ior : glass_ior(gslot);
        const GlassInterface gi_in = glass_interface(ray0.d, n_in, true, ior);
        if (out_refl_dep && p.secondary_mode >= 3 && gi_in.reflectance > 0.f) {
            const Vec flux_r = flux * gi_in.reflectance;
            if (peak(flux_r) > 1e-9f) {
                const Vec rdir = unit(ray0.d - n_in * (2.f * dot(ray0.d, n_in)));
                const Vec refl_org = p_in + n_in * (2.f * eps);
                if (rdir.y < -1e-4f && refl_org.y > 0.f) {
                    const float t_f = -refl_org.y / rdir.y;
                    if (t_f > eps && t_f < 4.f) {
                        const Vec p_f = refl_org + rdir * t_f;
                        if (fabsf(p_f.x) < table_nose_x && fabsf(p_f.z) < table_nose_z &&
                            !pocket_cutout({p_f.x, 0.f, p_f.z})) {
                            const Ray r_refl{refl_org, rdir};
                            const float lim_r = t_f - 3.f * eps;
                            bool blocked = false;
                            if (lim_r > eps) {
                                for (int s = 0; s < 16; ++s) {
                                    if (s == gslot || !(balls.c[s].y > -0.5f)) continue;
                                    float tb = 0.f;
                                    if (sphere_t(r_refl, balls.c[s], ball_surface_radius(s, 2), eps, lim_r, tb)) {
                                        blocked = true;
                                        break;
                                    }
                                }
                                if (!blocked) {
                                    const Vec inv_r = invdir(r_refl.d);
                                    if (any_hit_table_dispatch(room(), r_refl, inv_r, lim_r, false))
                                        blocked = true;
                                }
                            }
                            if (!blocked) {
                                out_refl_dep->valid = true;
                                out_refl_dep->entry_kind = 0u;
                                out_refl_dep->x = p_f.x;
                                out_refl_dep->z = p_f.z;
                                out_refl_dep->flux = flux_r;
                            }
                        }
                    }
                }
            }
        }
        const float t_prob_in = 1.f - gi_in.reflectance;
        if (!(t_prob_in > 1e-5f)) return dep;

        flux = flux * t_prob_in;
        Vec dir = glass_transmission_direction(ray0.d, n_in, gi_in);
        Vec org = p_in - n_in * (2.f * eps);

        // Trace up to 4 internal segments (direct exit + up to 3 internal reflections) until exit.
        for (int seg = 0; seg < 4; ++seg) {
            // Analytical chord exit from sphere gslot: origin is just inside sphere.
            const Vec oc = org - gc;
            const float b = dot(oc, dir);
            const float c = dot(oc, oc) - gr * gr;
            const float disc = b * b - c;
            if (!(disc >= 0.f)) return dep;
            const float t_ex = -b + sqrtf(disc);
            if (!(t_ex > eps)) return dep;
            if (!ignore_absorption) flux = flux * glass_attenuation(gslot, t_ex);
            const Vec p_ex = org + dir * t_ex;
            const Vec n_out = unit(p_ex - gc);
            const Vec n_geom = -n_out; // inward-facing normal for exiting ray
            const GlassInterface gi_ex = glass_interface(dir, n_geom, false, ior);
            const float t_prob_ex = 1.f - gi_ex.reflectance;
            if (t_prob_ex > 1e-4f &&
                (seg == 3 || primary_sobol_owen(p_in_entry, 4 + seg, qmc_seed) < t_prob_ex)) {
                // Deterministic on final segment (scale by t_prob_ex), Owen-Sobol QMC RR on seg 0..2 (dims 4..6).
                if (seg == 3) flux = flux * t_prob_ex;
                exit_dir = glass_transmission_direction(dir, n_geom, gi_ex);
                exit_org = p_ex + n_out * (2.f * eps);
                exited = true;
                break;
            }
            // Internal reflection
            if (seg == 3) return dep;
            if (!(t_prob_ex > 1e-4f)) {
                // Total internal reflection (reflectance == 1): keep full flux
            }
            dir = unit(dir + n_geom * (2.f * gi_ex.incident_cosine));
            org = p_ex + n_geom * (2.f * eps);
        }
    }
    if (!exited || !(exit_dir.y < -1e-4f) || !(exit_org.y > 0.f)) return dep;

    // Intersect exited photon with flat table slate y = 0.
    const float t_felt = -exit_org.y / exit_dir.y;
    if (!(t_felt > eps && t_felt < 4.f)) return dep;
    const Vec pf = exit_org + exit_dir * t_felt;
    if (fabsf(pf.x) >= table_nose_x || fabsf(pf.z) >= table_nose_z) return dep;
    if (pocket_cutout({pf.x, 0.f, pf.z})) return dep;

    // Check occlusion by other balls and static table geometry (cushions/rails/pockets) along exit ray -> felt.
    const Ray eray{exit_org, exit_dir};
    const float lim_f = t_felt - 3.f * eps;
    if (lim_f > eps) {
        for (int s = 0; s < 16; ++s) {
            if (s == gslot || !(balls.c[s].y > -0.5f)) continue;
            float tb = 0.f;
            if (sphere_t(eray, balls.c[s], ball_surface_radius(s, 2), eps, lim_f, tb)) return dep;
        }
        if (!segment_in_open_play_cavity(eray.o + eray.d * eps, eray.o + eray.d * lim_f) &&
            any_hit_table_dispatch(room(), eray, invdir(eray.d), lim_f, false))
            return dep;
    }

    dep.valid = true;
    dep.entry_kind = static_cast<std::uint8_t>(ent.entry_kind);
    dep.x = pf.x;
    dep.z = pf.z;
    dep.flux = flux;
    return dep;
#endif
}

#ifdef __CUDACC__

__global__ __launch_bounds__(128, 4)
void caustic_photon_trace_kernel(const __grid_constant__ CausticParams p) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= p.num_photons || !p.balls || !p.map_rgb || p.num_entries <= 0) return;

    PhotonDeposit refl_dep{};
    const PhotonDeposit dep = trace_caustic_photon(
        idx, p, *p.balls, -1.f, false, (p.secondary_mode >= 3) ? &refl_dep : nullptr);

    using namespace acg_scene_detail;
    auto splat_deposit = [&](const PhotonDeposit& d) {
        if (!d.valid) return;
        if (!(isfinite(d.x) && isfinite(d.z) &&
              isfinite(d.flux.x) && isfinite(d.flux.y) && isfinite(d.flux.z)))
            return;

        const float u = (d.x + table_nose_x) / (2.f * table_nose_x) * static_cast<float>(kMapW) - 0.5f;
        const float v = (d.z + table_nose_z) / (2.f * table_nose_z) * static_cast<float>(kMapH) - 0.5f;
        const int x0 = static_cast<int>(floorf(u));
        const int y0 = static_cast<int>(floorf(v));
        const float fx = u - static_cast<float>(x0);
        const float fy = v - static_cast<float>(y0);
        const float w00 = (1.f - fx) * (1.f - fy);
        const float w10 = fx * (1.f - fy);
        const float w01 = (1.f - fx) * fy;
        const float w11 = fx * fy;
        const float ex = d.flux.x * p.inv_texel_area;
        const float ey = d.flux.y * p.inv_texel_area;
        const float ez = d.flux.z * p.inv_texel_area;
        if (!(isfinite(ex) && isfinite(ey) && isfinite(ez))) return;
        // Clamp extreme single-photon grazing singularities (tighter 80 cap on conductor entries,
        // preserving full 400 cap on refractive glass caustics, scaled by photon count).
        const float peak_e = hi(ex, hi(ey, ez));
        const float ff_base = (d.entry_kind == 1u) ? 80.f : 400.f;
        const float ff_limit = hi(ff_base, ff_base * (262144.f / hi(1.f, static_cast<float>(p.num_photons))));
        const float sc = (peak_e > ff_limit) ? (ff_limit / peak_e) : 1.f;
        const float sx = ex * sc, sy = ey * sc, sz = ez * sc;
        if (!(isfinite(sx) && isfinite(sy) && isfinite(sz))) return;

        // Clamp splat coordinates to map edges so valid boundary photons conserve 100% of their flux.
        auto splat = [&](int tx, int ty, float wt) {
            if (!(wt > 0.f)) return;
            const int cx = (tx < 0) ? 0 : ((tx >= kMapW) ? (kMapW - 1) : tx);
            const int cy = (ty < 0) ? 0 : ((ty >= kMapH) ? (kMapH - 1) : ty);
            const size_t off = (static_cast<size_t>(cy) * static_cast<size_t>(kMapW) + static_cast<size_t>(cx)) * 3u;
            atomicAdd(&p.map_rgb[off + 0], sx * wt);
            atomicAdd(&p.map_rgb[off + 1], sy * wt);
            atomicAdd(&p.map_rgb[off + 2], sz * wt);
        };
        splat(x0,     y0,     w00);
        splat(x0 + 1, y0,     w10);
        splat(x0,     y0 + 1, w01);
        splat(x0 + 1, y0 + 1, w11);
    };
    splat_deposit(dep);
    if (p.secondary_mode >= 3) splat_deposit(refl_dep);
}

__global__ __launch_bounds__(128, 4)
void caustic_blur_h_kernel(const float* src, float* dst) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= kMapPixels) return;
    const int x = idx % kMapW;
    const int y = idx / kMapW;
    constexpr float kW[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    float r = 0.f, g = 0.f, b = 0.f;
    #pragma unroll
    for (int d = -2; d <= 2; ++d) {
        const int nx = (x + d < 0) ? 0 : ((x + d >= kMapW) ? (kMapW - 1) : (x + d));
        const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(kMapW) + static_cast<size_t>(nx)) * 3u;
        const float wt = kW[d + 2];
        r += wt * src[o + 0];
        g += wt * src[o + 1];
        b += wt * src[o + 2];
    }
    const size_t out_o = static_cast<size_t>(idx) * 3u;
    dst[out_o + 0] = r; dst[out_o + 1] = g; dst[out_o + 2] = b;
}

__global__ __launch_bounds__(128, 4)
void caustic_blur_v_kernel(const float* src, float* dst) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= kMapPixels) return;
    const int x = idx % kMapW;
    const int y = idx / kMapW;
    constexpr float kW[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    float r = 0.f, g = 0.f, b = 0.f;
    #pragma unroll
    for (int d = -2; d <= 2; ++d) {
        const int ny = (y + d < 0) ? 0 : ((y + d >= kMapH) ? (kMapH - 1) : (y + d));
        const size_t o = (static_cast<size_t>(ny) * static_cast<size_t>(kMapW) + static_cast<size_t>(x)) * 3u;
        const float wt = kW[d + 2];
        r += wt * src[o + 0];
        g += wt * src[o + 1];
        b += wt * src[o + 2];
    }
    const size_t out_o = static_cast<size_t>(idx) * 3u;
    dst[out_o + 0] = r; dst[out_o + 1] = g; dst[out_o + 2] = b;
}

// Evaluate smooth planar caustic radiance on Felt primary pixels (mesh_id == 0) into additive_rgb
// (or directly into linear_hdr when SVGF is disabled). Zero temporal lag on moving glass balls!
__global__ __launch_bounds__(128, 4)
void eval_caustic_felt_kernel(
    int w, int h, float footprint,
    const float* caustic_rgb,
    const acg_svgf::GBufferPixel* gbuf,
    float* dst_rgb,
    bool accumulate,
    bool gbuf_has_f0) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int total = w * h;
    if (idx >= total || !caustic_rgb || !dst_rgb) return;
    const int x = idx % w;
    const int y = idx / w;

    using namespace acg_scene_detail;
    float ar = 0.f, ag = 0.f, ab = 0.f;
    bool is_felt = false;
    if (gbuf) {
        const acg_svgf::GBufferPixel gb = gbuf[idx];
        // Include Felt pixels inside ACG_RT_GLASS_HALO (mesh_id == 0 even when gb.is_glass != 0)
        // so glass-ball halos never carve a 2px dark ring into refracted caustics.
        if (gb.mesh_id == 0) {
            is_felt = true;
            ar = gb.ar; ag = gb.ag; ab = gb.ab;
        }
    }
    if (!is_felt) {
        if (!accumulate) {
            dst_rgb[3 * idx + 0] = 0.f;
            dst_rgb[3 * idx + 1] = 0.f;
            dst_rgb[3 * idx + 2] = 0.f;
        }
        return;
    }

    const float qx = (static_cast<float>(x) + 0.5f - 0.5f * static_cast<float>(w)) * footprint;
    const float qz = ((static_cast<float>(y) + 0.5f - 0.5f * static_cast<float>(h)) * footprint
                      - camera_sin * radius) / camera_cos;
    if (fabsf(qx) >= table_nose_x || fabsf(qz) >= table_nose_z) {
        if (!accumulate) {
            dst_rgb[3 * idx + 0] = 0.f;
            dst_rgb[3 * idx + 1] = 0.f;
            dst_rgb[3 * idx + 2] = 0.f;
        }
        return;
    }

    const float u = (qx + table_nose_x) / (2.f * table_nose_x) * static_cast<float>(kMapW) - 0.5f;
    const float v = (qz + table_nose_z) / (2.f * table_nose_z) * static_cast<float>(kMapH) - 0.5f;
    const int x0 = static_cast<int>(floorf(u));
    const int y0 = static_cast<int>(floorf(v));
    const float fx = u - static_cast<float>(x0);
    const float fy = v - static_cast<float>(y0);
    auto sample_map = [&](int sx, int sy) -> Vec {
        const int cx = (sx < 0) ? 0 : ((sx >= kMapW) ? (kMapW - 1) : sx);
        const int cy = (sy < 0) ? 0 : ((sy >= kMapH) ? (kMapH - 1) : sy);
        const size_t o = (static_cast<size_t>(cy) * static_cast<size_t>(kMapW) + static_cast<size_t>(cx)) * 3u;
        return {caustic_rgb[o + 0], caustic_rgb[o + 1], caustic_rgb[o + 2]};
    };
    const Vec c00 = sample_map(x0, y0);
    const Vec c10 = sample_map(x0 + 1, y0);
    const Vec c01 = sample_map(x0, y0 + 1);
    const Vec c11 = sample_map(x0 + 1, y0 + 1);
    const Vec E = (c00 * (1.f - fx) + c10 * fx) * (1.f - fy) +
                  (c01 * (1.f - fx) + c11 * fx) * fy;
    // Exact Lambertian felt diffuse response: L_o = E_caustic * m.diffuse * (1 - f0) / pi.
    // When spec_demod >= 1, G-buffer stores m.diffuse + f0; subtract f0 before multiplying.
    const Vec f0 = felt_slate_f0();
    const float dr = gbuf_has_f0 ? hi(ar - f0.x, 0.f) : ar;
    const float dg = gbuf_has_f0 ? hi(ag - f0.y, 0.f) : ag;
    const float db = gbuf_has_f0 ? hi(ab - f0.z, 0.f) : ab;
    const float rr = (isfinite(E.x) && isfinite(dr)) ? (E.x * dr * ((1.f - f0.x) / pi)) : 0.f;
    const float rg = (isfinite(E.y) && isfinite(dg)) ? (E.y * dg * ((1.f - f0.y) / pi)) : 0.f;
    const float rb = (isfinite(E.z) && isfinite(db)) ? (E.z * db * ((1.f - f0.z) / pi)) : 0.f;
    if (accumulate) {
        dst_rgb[3 * idx + 0] += rr;
        dst_rgb[3 * idx + 1] += rg;
        dst_rgb[3 * idx + 2] += rb;
    } else {
        dst_rgb[3 * idx + 0] = rr;
        dst_rgb[3 * idx + 1] = rg;
        dst_rgb[3 * idx + 2] = rb;
    }
}

struct CudaCausticState {
    float* d_map = nullptr;
    float* d_tmp = nullptr;

    CudaCausticState() = default;
    CudaCausticState(const CudaCausticState&) = delete;
    CudaCausticState& operator=(const CudaCausticState&) = delete;

    void ensure() {
        if (!d_map) {
            const cudaError_t e1 = cudaMalloc(&d_map, static_cast<size_t>(kMapPixels) * 3u * sizeof(float));
            if (e1 != cudaSuccess) throw std::runtime_error(std::string("caustic cudaMalloc d_map: ") + cudaGetErrorString(e1));
        }
        if (!d_tmp) {
            const cudaError_t e2 = cudaMalloc(&d_tmp, static_cast<size_t>(kMapPixels) * 3u * sizeof(float));
            if (e2 != cudaSuccess) throw std::runtime_error(std::string("caustic cudaMalloc d_tmp: ") + cudaGetErrorString(e2));
        }
    }

    struct SecViewCache {
        bool valid = false;
        const float* map_rgb = nullptr;
        int secondary_mode = 0;
        int owen_sobol = 0;
    };
    static SecViewCache& sec_view_cache() {
        static SecViewCache c{};
        return c;
    }

    void release() noexcept {
        if (d_map) {
            auto& cache = sec_view_cache();
            if (cache.valid && cache.map_rgb == d_map) cache.valid = false;
            cudaFree(d_map);
            d_map = nullptr;
        }
        if (d_tmp) { cudaFree(d_tmp); d_tmp = nullptr; }
    }

    ~CudaCausticState() { release(); }

    bool last_has_entries = false;

    void trace_and_filter_async(
        const acg_scene_detail::Balls* d_balls,
        const acg_scene_detail::Balls& h_balls,
        int num_photons,
        std::uint32_t seed,
        cudaStream_t stream = 0,
        int secondary_mode = 0,
        float ball_time = 0.f) {
        ensure();
        const CausticParams cp = build_caustic_params(
            d_map, d_tmp, d_balls, h_balls, num_photons, seed, secondary_mode, ball_time);
        last_has_entries = (cp.num_entries > 0);
        const cudaError_t me = cudaMemsetAsync(d_map, 0, static_cast<size_t>(kMapPixels) * 3u * sizeof(float), stream);
        if (me != cudaSuccess) throw std::runtime_error(std::string("caustic cudaMemsetAsync: ") + cudaGetErrorString(me));
        if (cp.num_entries <= 0) return;
        const unsigned p_blocks = static_cast<unsigned>((cp.num_photons + 127) / 128);
        caustic_photon_trace_kernel<<<p_blocks, 128u, 0, stream>>>(cp);
        const unsigned m_blocks = static_cast<unsigned>((kMapPixels + 127) / 128);
        // Single 5-tap separable binomial pass (~sigma 1.0 texel ~ 2.5 mm crisp caustic focus).
        caustic_blur_h_kernel<<<m_blocks, 128u, 0, stream>>>(d_map, d_tmp);
        caustic_blur_v_kernel<<<m_blocks, 128u, 0, stream>>>(d_tmp, d_map);
    }

    static void sync_secondary_view_async(
        const float* d_map_ptr,
        int secondary_mode,
        int owen_sobol,
        cudaStream_t stream = 0) {
        (void)stream;
        const acg_scene_detail::SecondaryCausticView dev_view{
            (secondary_mode >= 1) ? d_map_ptr : nullptr,
            secondary_mode,
            owen_sobol
        };
        // Never leak a CUDA device pointer into host_sec_caustic.map_rgb.
        acg_scene_detail::host_sec_caustic = {nullptr, 0, owen_sobol};
        auto& cache = sec_view_cache();
        if (cache.valid &&
            cache.map_rgb == dev_view.map_rgb &&
            cache.secondary_mode == dev_view.secondary_mode &&
            cache.owen_sobol == dev_view.owen_sobol) {
            return;
        }
        const cudaError_t ce = cudaMemcpyToSymbol(
            acg_scene_detail::device_sec_caustic, &dev_view, sizeof(dev_view), 0,
            cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            throw std::runtime_error(std::string("caustic cudaMemcpyToSymbol: ") + cudaGetErrorString(ce));
        }
        cache.valid = true;
        cache.map_rgb = dev_view.map_rgb;
        cache.secondary_mode = dev_view.secondary_mode;
        cache.owen_sobol = dev_view.owen_sobol;
    }

    void shade_felt_async(
        int w, int h, float footprint,
        const acg_svgf::GBufferPixel* d_gbuf,
        float* d_dst_rgb,
        bool accumulate,
        bool gbuf_has_f0 = false,
        cudaStream_t stream = 0) const {
        if (!d_map || !d_dst_rgb || w <= 0 || h <= 0) return;
        const unsigned blocks = static_cast<unsigned>((static_cast<size_t>(w) * static_cast<size_t>(h) + 127u) / 128u);
        eval_caustic_felt_kernel<<<blocks, 128u, 0, stream>>>(
            w, h, footprint, d_map, d_gbuf, d_dst_rgb, accumulate, gbuf_has_f0);
    }
};

#endif // __CUDACC__

} // namespace acg_caustic

#endif // ACG_CAUSTIC_CUDA_CUH_INCLUDED

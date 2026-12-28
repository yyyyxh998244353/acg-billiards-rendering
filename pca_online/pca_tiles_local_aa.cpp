// Render 20x20 felt tiles under locally enumerated point lights with selectable
// anti-aliasing & static-rail-occlusion modes:
//   mode 0: 1x1 pixel center, no static occlusion (baseline)
//   mode 1: 1x1 pixel center + static rail/cushion occlusion (skip_balls=true)
//   mode 2: 2x2 stratified box filter + static occlusion
//   mode 3: 4x4 stratified box filter + static occlusion
//   mode 4: 4x4 Gaussian filter (sigma=0.45 px, span [-0.75, +0.75]) + static occlusion
//
// Usage: pca_tiles_local_aa <mode> <tile-list.txt> <out-dir> <start> <end>
#include "scene.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace acg_scene_detail;

namespace {
constexpr int ROI = 20;
constexpr int W = 640, H = 360;
constexpr int ROP = ROI * ROI;

struct Shell {
    float r;
    int n_ang;
    float ys[3];
    int n_y;
};

constexpr Shell kShells[] = {
    {0.06f, 16, {0.015f, 0.043f, 0.075f}, 3},  // 48
    {0.11f, 20, {0.015f, 0.043f, 0.075f}, 3},  // 60
    {0.18f, 24, {0.020f, 0.050f, 0.085f}, 3},  // 72
    {0.30f, 24, {0.025f, 0.060f, 0.100f}, 3},  // 72
    {0.50f, 24, {0.030f, 0.075f, 0.150f}, 3},  // 72
    {0.85f, 20, {0.050f, 0.150f, 0.350f}, 3},  // 60
    {1.50f,  8, {0.600f, 1.400f, 0.000f}, 2},  // 16
};

std::vector<Vec> build_local_lights(float cx, float cz) {
    std::vector<Vec> lights;
    lights.reserve(413);
    // 4 short edge line lights: 3 points along each bar (u = 0.15, 0.5, 0.85)
    for (int i = 0; i < 4; ++i) {
        lights.push_back(edge_line_sample(i, 0.15f));
        lights.push_back(edge_line_sample(i, 0.50f));
        lights.push_back(edge_line_sample(i, 0.85f));
    }
    // 1 stage-2 fill light
    lights.push_back(point_light_position);
    // 400 local lights around (cx, 0, cz)
    for (const auto& s : kShells) {
        for (int yi = 0; yi < s.n_y; ++yi) {
            const float y = s.ys[yi];
            for (int ai = 0; ai < s.n_ang; ++ai) {
                const float ang = (2.f * pi * static_cast<float>(ai)) / static_cast<float>(s.n_ang);
                float lx = cx + s.r * std::cos(ang);
                float lz = cz + s.r * std::sin(ang);
                // Ball/indirect local sources below rail_top+0.1 cannot sit inside or behind the solid rails;
                // clamping them inside the playing bed prevents bogus hard cushion-shadow steps in interior tiles.
                if (y < 0.25f) {
                    lx = std::clamp(lx, -(table_nose_x - 0.02f), table_nose_x - 0.02f);
                    lz = std::clamp(lz, -(table_nose_z - 0.02f), table_nose_z - 0.02f);
                }
                lights.push_back(Vec{lx, y, lz});
            }
        }
    }
    return lights;
}

struct SubSample {
    float dx, dy, w;
};

std::vector<SubSample> build_kernel(int mode) {
    std::vector<SubSample> k;
    if (mode <= 1) {
        k.push_back({0.5f, 0.5f, 1.f});
    } else if (mode == 2) {
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 2; ++i)
                k.push_back({(i + 0.5f) / 2.f, (j + 0.5f) / 2.f, 0.25f});
    } else if (mode == 3) {
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i)
                k.push_back({(i + 0.5f) / 4.f, (j + 0.5f) / 4.f, 1.f / 16.f});
    } else {
        // mode 4: 4x4 Gaussian filter, sigma = 0.45 px, offsets in [-0.75, +0.75] around pixel center (0.5, 0.5)
        constexpr float sigma = 0.45f;
        constexpr float inv2s2 = 1.f / (2.f * sigma * sigma);
        float wsum = 0.f;
        for (int j = 0; j < 4; ++j) {
            const float oy = -0.75f + (j + 0.5f) * (1.5f / 4.f);
            for (int i = 0; i < 4; ++i) {
                const float ox = -0.75f + (i + 0.5f) * (1.5f / 4.f);
                const float w = std::exp(-(ox * ox + oy * oy) * inv2s2);
                k.push_back({0.5f + ox, 0.5f + oy, w});
                wsum += w;
            }
        }
        for (auto& s : k) s.w /= wsum;
    }
    return k;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: pca_tiles_local_aa <mode 0..4> <tile-list> <out-dir> <start> <end>\n";
        return 2;
    }
    const int mode = std::atoi(argv[1]);
    const bool use_static_occ = (mode >= 1);

    std::ifstream list(argv[2]);
    if (!list) {
        std::cerr << "cannot open tile list: " << argv[2] << '\n';
        return 3;
    }
    std::vector<std::pair<int, int>> tiles;
    int tx, ty;
    while (list >> tx >> ty) tiles.emplace_back(tx, ty);

    int start = std::max(0, std::atoi(argv[4]));
    int end = std::min(static_cast<int>(tiles.size()), std::atoi(argv[5]));
    std::filesystem::path outdir(argv[3]);
    std::filesystem::create_directories(outdir);

    const float pitch = camera_pixel_width(W, H);
    const Vec unit_white{1.f, 1.f, 1.f};
    const Vec geometric{0, 1, 0};
    const Vec wo{0, camera_cos, camera_sin};
    const Balls balls{};
    const auto kernel = build_kernel(mode);
    const int ns = static_cast<int>(kernel.size());
    const int nlights = static_cast<int>(build_local_lights(0.f, 0.f).size());
    std::vector<float> block(static_cast<std::size_t>(nlights) * ROP * 3);

    const float footprint = (0.5f * pitch) / camera_cos;
    for (int t = start; t < end; ++t) {
        const int x0 = tiles[t].first * ROI;
        const int y0 = tiles[t].second * ROI;

        // Precompute sub-pixel surface points, materials, relief normals, BRDF views.
        std::vector<Vec> sp(static_cast<std::size_t>(ROP) * ns);
        std::vector<Material> sm(static_cast<std::size_t>(ROP) * ns);
        std::vector<Vec> sn(static_cast<std::size_t>(ROP) * ns);
        std::vector<BrdfView> sv(static_cast<std::size_t>(ROP) * ns);

        for (int yy = 0; yy < ROI; ++yy) {
            for (int xx = 0; xx < ROI; ++xx) {
                const int i = yy * ROI + xx;
                for (int s = 0; s < ns; ++s) {
                    const int idx = i * ns + s;
                    const Ray guide = camera_guide(
                        camera_plane(static_cast<float>(x0 + xx) + kernel[s].dx,
                                     static_cast<float>(y0 + yy) + kernel[s].dy, W, H, pitch), 2);
                    Vec p = camera_receiver(guide);
                    p.y = 0.f;
                    Hit hit{0.f, geometric, Felt, -1};
                    Material m = material(hit, p, balls, 0.0f, 2, footprint);
                    Vec n = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, true) : geometric;
                    sp[idx] = p;
                    sm[idx] = m;
                    sn[idx] = n;
                    sv[idx] = prepare_brdf_view(m, n, wo);
                }
            }
        }
        const float cx = 0.5f * (sp[0].x + sp[(ROP - 1) * ns].x);
        const float cz = 0.5f * (sp[0].z + sp[(ROP - 1) * ns].z);
        const auto lights = build_local_lights(cx, cz);

        std::size_t outoff = 0;
        for (int li = 0; li < nlights; ++li) {
            const Vec L = lights[li];
            const int skip_lamp = (li < 12) ? (li / 3) : -1;
            for (int i = 0; i < ROP; ++i) {
                Vec acc{};
                for (int s = 0; s < ns; ++s) {
                    const int idx = i * ns + s;
                    const Vec p = sp[idx];
                    const Vec org = p + geometric * eps;
                    float vis = 1.f;
                    if (use_static_occ) {
                        const Vec delta = L - p;
                        const float dist = std::sqrt(dot(delta, delta));
                        if (!(dist > 1e-4f)) continue;
                        const Ray ray{org, delta * (1.f / dist)};
                        const float limit = dist - 2.f * eps;
                        if (!(limit > eps)) continue;
                        vis = visibility_with_inverse(ray, invdir(ray.d), limit, balls, 2, false, false, false, true, skip_lamp);
                        if (vis == 0.f) continue;
                    }
                    const Vec v = direct_sample(p, sn[idx], wo, org, L, unit_white,
                                                false, sm[idx], sv[idx], balls, 2, vis, false, geometric);
                    acc = acc + v * kernel[s].w;
                }
                block[outoff++] = acc.x;
                block[outoff++] = acc.y;
                block[outoff++] = acc.z;
            }
        }

        std::ostringstream name;
        name << "tile_" << std::setw(2) << std::setfill('0') << tiles[t].first << '_'
             << std::setw(2) << std::setfill('0') << tiles[t].second << ".bin";
        std::ofstream out(outdir / name.str(), std::ios::binary);
        out.write(reinterpret_cast<const char*>(block.data()),
                  static_cast<std::streamsize>(block.size() * sizeof(float)));
    }
    return 0;
}

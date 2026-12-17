#ifndef ACG_ADAPTIVE_SAMPLING_H_INCLUDED
#define ACG_ADAPTIVE_SAMPLING_H_INCLUDED

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

namespace acg_adaptive {

enum class Mode : int { Off = 0, Luminance = 1, Variance = 2 };

struct TileStats {
    double mean_luma = 0.0;
    double mean_var = 0.0; // Mean within-pixel display-RGB sample variance across the tile.
    int pixel_count = 0;
    int allocated_spp = 0;
};

struct AllocationSummary {
    int min_spp = 0;
    int max_spp = 0;
    double avg_main_spp = 0.0;
    double avg_total_spp = 0.0;
    std::uint64_t total_main_samples = 0;
};

// Map linear radiance channel to normalized display sRGB [0, 1] matching render.cu's Reinhard + sRGB.
inline float linear_to_display_unit(float linear) {
    if (!(linear > 0.0f) || !std::isfinite(linear)) return 0.0f;
    const float t = linear > 1.0f ? 1.0f - 1.0f / (1.0f + linear) : linear / (1.0f + linear);
    return t <= 0.0031308f ? 12.92f * t : 1.055f * std::pow(t, 1.0f / 2.4f) - 0.055f;
}

inline float display_luma(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

// Allocate main-pass spp per tile subject to exact (or near-exact) total sample budget
// (target_spp - pilot_spp) * total_pixels, bounded by [min_spp, max_spp].
// Luminance mode allocates proportionally to tile mean display luminance.
// Variance mode uses Neyman optimal allocation proportional to sqrt(tile_sample_variance).
inline AllocationSummary allocate_tile_spp(std::vector<TileStats>& tiles, Mode mode,
                                           int target_spp, int pilot_spp,
                                           int min_spp_req = 1, int max_spp_req = 0) {
    AllocationSummary summary{};
    if (tiles.empty() || mode == Mode::Off) return summary;
    const int main_avg = std::max(1, target_spp - pilot_spp);
    const int min_spp = std::clamp(min_spp_req, 1, main_avg);
    const int max_spp = max_spp_req > 0 ? std::max(max_spp_req, main_avg)
                                        : std::max(main_avg, std::min(512, main_avg * 6));
    std::uint64_t total_pixels = 0;
    std::vector<double> weights(tiles.size(), 0.0);
    for (size_t i = 0; i < tiles.size(); ++i) {
        total_pixels += static_cast<std::uint64_t>(tiles[i].pixel_count);
        if (mode == Mode::Luminance) {
            weights[i] = std::max(tiles[i].mean_luma, 1.0e-4);
        } else {
            // Neyman allocation: n_i proportional to sigma_i = sqrt(var_i).
            weights[i] = std::sqrt(std::max(tiles[i].mean_var, 1.0e-8));
        }
    }
    const double target_samples = double(main_avg) * double(total_pixels);
    const auto eval_scale = [&](double scale) {
        double sum = 0.0;
        for (size_t i = 0; i < tiles.size(); ++i) {
            const double spp = std::clamp(scale * weights[i], double(min_spp), double(max_spp));
            sum += spp * double(tiles[i].pixel_count);
        }
        return sum;
    };
    double lo = 0.0, hi = 1.0;
    while (eval_scale(hi) < target_samples && hi < 1.0e12) hi *= 2.0;
    for (int iter = 0; iter < 60; ++iter) {
        const double mid = 0.5 * (lo + hi);
        if (eval_scale(mid) < target_samples) lo = mid;
        else hi = mid;
    }
    const double scale = 0.5 * (lo + hi);
    std::uint64_t used = 0;
    struct Remainder {
        size_t idx;
        double frac;
    };
    std::vector<Remainder> rem;
    rem.reserve(tiles.size());
    for (size_t i = 0; i < tiles.size(); ++i) {
        const double exact = std::clamp(scale * weights[i], double(min_spp), double(max_spp));
        const int base = std::clamp(int(std::floor(exact)), min_spp, max_spp);
        tiles[i].allocated_spp = base;
        used += static_cast<std::uint64_t>(base) * static_cast<std::uint64_t>(tiles[i].pixel_count);
        if (base < max_spp) rem.push_back({i, exact - double(base)});
    }
    const std::uint64_t target_u64 = static_cast<std::uint64_t>(main_avg) * total_pixels;
    if (used < target_u64 && !rem.empty()) {
        std::sort(rem.begin(), rem.end(), [](const Remainder& a, const Remainder& b) {
            return a.frac > b.frac;
        });
        for (const auto& r : rem) {
            const auto add = static_cast<std::uint64_t>(tiles[r.idx].pixel_count);
            if (used + add / 2 > target_u64) continue;
            tiles[r.idx].allocated_spp += 1;
            used += add;
            if (used >= target_u64) break;
        }
    }
    summary.min_spp = tiles[0].allocated_spp;
    summary.max_spp = tiles[0].allocated_spp;
    for (const auto& t : tiles) {
        summary.min_spp = std::min(summary.min_spp, t.allocated_spp);
        summary.max_spp = std::max(summary.max_spp, t.allocated_spp);
    }
    summary.total_main_samples = used;
    summary.avg_main_spp = total_pixels ? double(used) / double(total_pixels) : 0.0;
    summary.avg_total_spp = summary.avg_main_spp + double(pilot_spp);
    return summary;
}

inline void dump_tile_csv(const std::string& path, int tx_count, int ty_count, int tile_px,
                          int w, int h, const std::vector<TileStats>& tiles) {
    std::ofstream out(path);
    if (!out) return;
    out << "tx,ty,x0,y0,x1,y1,pixels,mean_luma,std_dev,allocated_spp\n";
    out << std::fixed << std::setprecision(6);
    for (int ty = 0; ty < ty_count; ++ty) {
        for (int tx = 0; tx < tx_count; ++tx) {
            const auto& t = tiles[size_t(ty) * tx_count + tx];
            const int x0 = tx * tile_px, y0 = ty * tile_px;
            const int x1 = std::min(w, x0 + tile_px), y1 = std::min(h, y0 + tile_px);
            out << tx << ',' << ty << ',' << x0 << ',' << y0 << ',' << x1 << ',' << y1 << ','
                << t.pixel_count << ',' << t.mean_luma << ',' << std::sqrt(std::max(0.0, t.mean_var)) << ','
                << t.allocated_spp << '\n';
        }
    }
}

} // namespace acg_adaptive

#endif // ACG_ADAPTIVE_SAMPLING_H_INCLUDED

#ifndef ACG_SVGF_H_INCLUDED
#define ACG_SVGF_H_INCLUDED

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_OPENMP) && !defined(__CUDACC__)
#include <omp.h>
#endif

// Spatiotemporal Variance-Guided Filtering (Schied et al., HPG 2017) for low-spp
// billiards sequences. Operates in linear demodulated irradiance space with exact
// analytic ball reprojection, moment estimation, and variance-guided a-trous filtering.
//
// Modes:
//   1 = Standard SVGF (Schied 2017): pure geometric reprojection acceptance.
//       Exposes temporal ghosting on moving cast shadows over static felt.
//   2 = Variance-clamped SVGF: clips reprojected history to a 3x3 same-mesh
//       neighborhood color box and caps effective history length on large deviations
//       to suppress moving-shadow ghosting.
namespace acg_svgf {

struct GBufferPixel {
    float nx = 0.f, ny = 0.f, nz = 0.f;
    float depth = 0.f;
    float ar = 1.f, ag = 1.f, ab = 1.f; // Demodulation albedo (1,1,1 when not demodulated).
    std::int16_t mesh_id = -1;          // 0=felt, 100+slot=ball, 1..31=other static surface, -1=miss.
    std::uint8_t demodulate = 0;        // 1 if radiance was divided by albedo before filtering.
    std::uint8_t is_glass = 0;          // 1 for refractive glass balls (preserve sharp highlights).
};

struct HistoryPixel {
    float r = 0.f, g = 0.f, b = 0.f;
    float m1 = 0.f, m2 = 0.f; // First and second luminance moments.
    float history_len = 0.f;
};

struct alignas(16) AtrousColor {
    float r, g, b, lum;
};

struct alignas(16) AtrousGeom {
    float nx, ny, nz, depth;
};

struct Stats {
    double accept_rate = 0.0;
    double clamp_rate = 0.0;
    int a_trous_levels = 4;
    int kernel_size = 5;
};

inline float luma(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

inline float safe_div(float v, float a) {
    return a > 1.e-4f ? v / a : v;
}

inline float pow128(float x) {
    if (x >= 1.f) return 1.f;
    if (!(x > 0.f)) return 0.f;
    x *= x; x *= x; x *= x; x *= x; x *= x; x *= x; x *= x; // x^128
    return x;
}

// Fast inline exp(-x) for x >= 0 (returns 0 for x >= 16).
// Uses exact base-2 range reduction exp(-x) = 2^(-k) * 2^(-f), f in [0, 1),
// with a degree-4 minimax polynomial for 2^(-f). Max relative error < 2e-4.
inline float fast_exp_neg(float x) {
    if (!(x > 0.f)) return 1.f;
    if (x >= 16.f) return 0.f;
    const float y = x * 1.4426950408889634f; // x / ln(2)
    const int k = static_cast<int>(y);
    const float f = y - static_cast<float>(k);
    // Degree-4 polynomial matching 2^(-f) on [0, 1] to ~1.5e-5 max absolute error.
    const float p = 1.0f + f * (-0.69314718f + f * (0.24022651f + f * (-0.05550411f + f * 0.00842478f)));
    const std::uint32_t bits = static_cast<std::uint32_t>(127 - k) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}

class FilterState {
public:
    void reset(int w, int h) {
        w_ = w;
        h_ = h;
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        prev_gbuf_.clear();
        prev_hist_.assign(n, HistoryPixel{});
        has_prev_ = false;
        grad_z_.resize(n);
        irrad_.resize(n * 3);
        accum_.resize(n);
        ping_col_.resize(n);
        pong_col_.resize(n);
        ping_var_.resize(n);
        pong_var_.resize(n);
        smooth_var_.resize(n);
        geom_.resize(n);
        mesh_id_.resize(n);
        flags_.resize(n);
        next_hist_.resize(n);
    }

    // Filter one frame in place: `linear_rgb` holds raw linear HDR RGB (length 3*w*h) on entry
    // and receives reconstructed linear HDR RGB (remodulated) on exit.
    // `ball_dx[16]`, `ball_dy[16]` are per-ball screen-space motion (curr_px - prev_px).
    // `kernel_size` is 5 (default 5x5 B3-spline) or 3 (compact 3x3 tent).
    Stats process(float* linear_rgb, const GBufferPixel* gbuf,
                  const float ball_dx[16], const float ball_dy[16],
                  int mode, int levels = 4, int kernel_size = 5) {
        Stats stats{};
        stats.a_trous_levels = levels;
        stats.kernel_size = (kernel_size == 3) ? 3 : 5;
        const int w = w_, h = h_;
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);

        // 1. Demodulate linear radiance, pack compact geometry/mesh tables, compute depth gradient.
#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp parallel for schedule(static)
#endif
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = static_cast<size_t>(y) * w + x;
                const GBufferPixel& g = gbuf[i];
                const float r = std::isfinite(linear_rgb[3 * i + 0]) ? std::max(0.f, linear_rgb[3 * i + 0]) : 0.f;
                const float gr = std::isfinite(linear_rgb[3 * i + 1]) ? std::max(0.f, linear_rgb[3 * i + 1]) : 0.f;
                const float b = std::isfinite(linear_rgb[3 * i + 2]) ? std::max(0.f, linear_rgb[3 * i + 2]) : 0.f;
                if (g.demodulate) {
                    irrad_[3 * i + 0] = safe_div(r, g.ar);
                    irrad_[3 * i + 1] = safe_div(gr, g.ag);
                    irrad_[3 * i + 2] = safe_div(b, g.ab);
                } else {
                    irrad_[3 * i + 0] = r;
                    irrad_[3 * i + 1] = gr;
                    irrad_[3 * i + 2] = b;
                }
                geom_[i] = {g.nx, g.ny, g.nz, g.depth};
                mesh_id_[i] = g.mesh_id;
                flags_[i] = static_cast<std::uint8_t>((g.demodulate ? 1u : 0u) | (g.is_glass ? 2u : 0u));
                float gz = 0.f;
                if (x + 1 < w && gbuf[i + 1].mesh_id == g.mesh_id)
                    gz = std::max(gz, std::fabs(gbuf[i + 1].depth - g.depth));
                if (x > 0 && gbuf[i - 1].mesh_id == g.mesh_id)
                    gz = std::max(gz, std::fabs(gbuf[i - 1].depth - g.depth));
                if (y + 1 < h && gbuf[i + w].mesh_id == g.mesh_id)
                    gz = std::max(gz, std::fabs(gbuf[i + w].depth - g.depth));
                if (y > 0 && gbuf[i - w].mesh_id == g.mesh_id)
                    gz = std::max(gz, std::fabs(gbuf[i - w].depth - g.depth));
                grad_z_[i] = gz;
            }
        }

        // 2. Temporal reprojection and moment accumulation.
        std::uint64_t accepted = 0, clamped = 0;
        const bool clamp_history = (mode >= 2);
#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp parallel for schedule(static) reduction(+:accepted,clamped)
#endif
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = static_cast<size_t>(y) * w + x;
                const GBufferPixel& g = gbuf[i];
                const float cr = irrad_[3 * i + 0];
                const float cg = irrad_[3 * i + 1];
                const float cb = irrad_[3 * i + 2];
                const float clum = luma(cr, cg, cb);

                bool valid_hist = false;
                float pr = 0.f, pg = 0.f, pb = 0.f, pm1 = 0.f, pm2 = 0.f, plen = 0.f;
                if (has_prev_ && g.mesh_id >= 0 && !g.is_glass) {
                    float px = float(x), py = float(y);
                    if (g.mesh_id >= 100 && g.mesh_id < 116) {
                        const int slot = g.mesh_id - 100;
                        px -= ball_dx[slot];
                        py -= ball_dy[slot];
                    }
                    const int x0 = int(std::floor(px)), y0 = int(std::floor(py));
                    const float fx = px - float(x0), fy = py - float(y0);
                    const float ws[4] = {(1.f - fx) * (1.f - fy), fx * (1.f - fy),
                                         (1.f - fx) * fy, fx * fy};
                    const int ox[4] = {0, 1, 0, 1}, oy[4] = {0, 0, 1, 1};
                    float wsum = 0.f;
                    const float z_tol = std::max(0.025f, 3.0f * grad_z_[i]);
                    for (int k = 0; k < 4; ++k) {
                        const int sx = x0 + ox[k], sy = y0 + oy[k];
                        if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
                        const size_t si = static_cast<size_t>(sy) * w + sx;
                        const GBufferPixel& pg_buf = prev_gbuf_[si];
                        if (pg_buf.mesh_id != g.mesh_id) continue;
                        if (std::fabs(pg_buf.depth - g.depth) > z_tol) continue;
                        const float ndot = g.nx * pg_buf.nx + g.ny * pg_buf.ny + g.nz * pg_buf.nz;
                        if (ndot < 0.90f) continue;
                        const float wk = ws[k];
                        const HistoryPixel& hp = prev_hist_[si];
                        if (hp.history_len <= 0.f) continue;
                        pr += wk * hp.r;
                        pg += wk * hp.g;
                        pb += wk * hp.b;
                        pm1 += wk * hp.m1;
                        pm2 += wk * hp.m2;
                        plen += wk * hp.history_len;
                        wsum += wk;
                    }
                    if (wsum > 0.01f) {
                        const float inv = 1.f / wsum;
                        pr *= inv; pg *= inv; pb *= inv;
                        pm1 *= inv; pm2 *= inv; plen *= inv;
                        valid_hist = true;
                    }
                }

                HistoryPixel out{};
                if (valid_hist) {
                    ++accepted;
                    float hist_cap = 32.f;
                    if (clamp_history) {
                        float sr = 0.f, sg = 0.f, sb = 0.f;
                        float s2r = 0.f, s2g = 0.f, s2b = 0.f;
                        int cnt = 0;
                        const int y0_n = y > 0 ? y - 1 : 0;
                        const int y1_n = y + 1 < h ? y + 1 : h - 1;
                        const int x0_n = x > 0 ? x - 1 : 0;
                        const int x1_n = x + 1 < w ? x + 1 : w - 1;
                        for (int ny = y0_n; ny <= y1_n; ++ny) {
                            const size_t row_off = static_cast<size_t>(ny) * w;
                            for (int nx = x0_n; nx <= x1_n; ++nx) {
                                const size_t ni = row_off + nx;
                                if (mesh_id_[ni] != g.mesh_id) continue;
                                const float vr = irrad_[3 * ni + 0];
                                const float vg = irrad_[3 * ni + 1];
                                const float vb = irrad_[3 * ni + 2];
                                sr += vr; sg += vg; sb += vb;
                                s2r += vr * vr; s2g += vg * vg; s2b += vb * vb;
                                ++cnt;
                            }
                        }
                        if (cnt >= 3) {
                            const float inv_c = 1.f / float(cnt);
                            const float mr = sr * inv_c, mg = sg * inv_c, mb = sb * inv_c;
                            const float vr = std::sqrt(std::max(0.f, s2r * inv_c - mr * mr));
                            const float vg = std::sqrt(std::max(0.f, s2g * inv_c - mg * mg));
                            const float vb = std::sqrt(std::max(0.f, s2b * inv_c - mb * mb));
                            constexpr float gamma = 1.5f;
                            const float cr_cl = std::clamp(pr, mr - gamma * vr, mr + gamma * vr);
                            const float cg_cl = std::clamp(pg, mg - gamma * vg, mg + gamma * vg);
                            const float cb_cl = std::clamp(pb, mb - gamma * vb, mb + gamma * vb);
                            if (cr_cl != pr || cg_cl != pg || cb_cl != pb) {
                                ++clamped;
                                pr = cr_cl; pg = cg_cl; pb = cb_cl;
                                const float plum = luma(pr, pg, pb);
                                pm1 = plum;
                                pm2 = plum * plum;
                                hist_cap = 4.f;
                            }
                        }
                    }
                    const float new_len = std::min(plen + 1.f, hist_cap);
                    const float alpha = std::max(0.20f, 1.f / new_len);
                    out.r = (1.f - alpha) * pr + alpha * cr;
                    out.g = (1.f - alpha) * pg + alpha * cg;
                    out.b = (1.f - alpha) * pb + alpha * cb;
                    out.m1 = (1.f - alpha) * pm1 + alpha * clum;
                    out.m2 = (1.f - alpha) * pm2 + alpha * clum * clum;
                    out.history_len = new_len;
                } else {
                    out.r = cr; out.g = cg; out.b = cb;
                    out.m1 = clum; out.m2 = clum * clum;
                    out.history_len = 1.f;
                }
                accum_[i] = out;
                ping_col_[i] = {out.r, out.g, out.b, luma(out.r, out.g, out.b)};
                ping_var_[i] = std::max(0.f, out.m2 - out.m1 * out.m1);
            }
        }
        stats.accept_rate = n ? double(accepted) / double(n) : 0.0;
        stats.clamp_rate = accepted ? double(clamped) / double(accepted) : 0.0;

        // 3. Spatial 3x3 moment estimation for short history (history_len < 4, Schied 2017 Sec. 4.2).
#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp parallel for schedule(static)
#endif
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = static_cast<size_t>(y) * w + x;
                const HistoryPixel& cur = accum_[i];
                const std::int16_t mid = mesh_id_[i];
                if (cur.history_len >= 4.f || mid < 0 || (flags_[i] & 2u)) continue;
                const AtrousGeom& g = geom_[i];
                float wsum = 0.f, m1 = 0.f, m2 = 0.f;
                float sr = 0.f, sg = 0.f, sb = 0.f;
                const float inv_z_tol = 1.f / std::max(0.02f, 3.0f * grad_z_[i]);
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= h) continue;
                    const size_t row_off = static_cast<size_t>(ny) * w;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = x + dx;
                        if (nx < 0 || nx >= w) continue;
                        const size_t ni = row_off + nx;
                        if (mesh_id_[ni] != mid) continue;
                        const AtrousGeom& ng = geom_[ni];
                        const float wz = fast_exp_neg(std::fabs(g.depth - ng.depth) * inv_z_tol);
                        const float wn = (mid == 0) ? 1.f : pow128(std::max(0.f, g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz));
                        const float w_ij = wz * wn;
                        const HistoryPixel& nh = accum_[ni];
                        const float nl = luma(nh.r, nh.g, nh.b);
                        sr += w_ij * nh.r; sg += w_ij * nh.g; sb += w_ij * nh.b;
                        m1 += w_ij * nl; m2 += w_ij * nl * nl;
                        wsum += w_ij;
                    }
                }
                if (wsum > 1.e-5f) {
                    const float inv = 1.f / wsum;
                    const float mean1 = m1 * inv;
                    const float var = std::max(0.f, m2 * inv - mean1 * mean1);
                    ping_var_[i] = var * (4.f / std::max(1.f, cur.history_len));
                    const float rr = sr * inv, rg = sg * inv, rb = sb * inv;
                    ping_col_[i] = {rr, rg, rb, luma(rr, rg, rb)};
                }
            }
        }

        // 4. Multi-level variance-guided a-trous wavelet filter (Schied 2017 Sec. 4.3).
        static constexpr float g_var[3] = {1.f / 4.f, 1.f / 8.f, 1.f / 16.f};
        AtrousColor* src_col = ping_col_.data();
        AtrousColor* dst_col = pong_col_.data();
        float* src_var = ping_var_.data();
        float* dst_var = pong_var_.data();
        const bool compact_3x3 = (stats.kernel_size == 3);

        for (int lvl = 0; lvl < levels; ++lvl) {
            const int step = 1 << lvl;
            // Pre-filter 3x3 Gaussian variance in one cache-coherent sequential pass.
#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp parallel for schedule(static)
#endif
            for (int y = 0; y < h; ++y) {
                const int y0 = y > 0 ? y - 1 : 0;
                const int y1 = y + 1 < h ? y + 1 : h - 1;
                for (int x = 0; x < w; ++x) {
                    const size_t i = static_cast<size_t>(y) * w + x;
                    const std::int16_t mid = mesh_id_[i];
                    if (mid < 0 || (flags_[i] & 2u)) {
                        smooth_var_[i] = src_var[i];
                        continue;
                    }
                    const int x0 = x > 0 ? x - 1 : 0;
                    const int x1 = x + 1 < w ? x + 1 : w - 1;
                    float fv = 0.f, vw = 0.f;
                    for (int ny = y0; ny <= y1; ++ny) {
                        const int ady = std::abs(ny - y);
                        const size_t ro = static_cast<size_t>(ny) * w;
                        for (int nx = x0; nx <= x1; ++nx) {
                            const size_t ni = ro + nx;
                            if (mesh_id_[ni] != mid) continue;
                            const float kw = g_var[ady + std::abs(nx - x)];
                            fv += kw * src_var[ni];
                            vw += kw;
                        }
                    }
                    smooth_var_[i] = vw > 0.f ? fv / vw : src_var[i];
                }
            }

            if (compact_3x3) {
                run_atrous_level<1>(src_col, dst_col, src_var, dst_var, step, lvl == 0);
            } else {
                run_atrous_level<2>(src_col, dst_col, src_var, dst_var, step, lvl == 0);
            }
            std::swap(src_col, dst_col);
            std::swap(src_var, dst_var);
        }
        if (levels == 0) {
            next_hist_ = accum_;
        }

        // 5. Remodulate by albedo back into `linear_rgb`.
#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp parallel for schedule(static)
#endif
        for (size_t i = 0; i < n; ++i) {
            const GBufferPixel& g = gbuf[i];
            const AtrousColor& c = src_col[i];
            if (g.demodulate) {
                linear_rgb[3 * i + 0] = c.r * g.ar;
                linear_rgb[3 * i + 1] = c.g * g.ag;
                linear_rgb[3 * i + 2] = c.b * g.ab;
            } else {
                linear_rgb[3 * i + 0] = c.r;
                linear_rgb[3 * i + 1] = c.g;
                linear_rgb[3 * i + 2] = c.b;
            }
        }

        // Save history & G-buffer for next frame.
        prev_gbuf_.assign(gbuf, gbuf + n);
        prev_hist_.swap(next_hist_);
        has_prev_ = true;
        return stats;
    }

private:
    template<int Radius>
    void run_atrous_level(const AtrousColor* src_col, AtrousColor* dst_col,
                          const float* src_var, float* dst_var,
                          int step, bool write_history) {
        static_assert(Radius == 1 || Radius == 2);
        constexpr float k1[3] = {Radius == 1 ? 0.5f : 3.f / 8.f,
                                 Radius == 1 ? 0.25f : 1.f / 4.f,
                                 Radius == 1 ? 0.f : 1.f / 16.f};
        constexpr float w0 = k1[0] * k1[0];
        const int w = w_, h = h_;
        const std::int16_t* const mids = mesh_id_.data();
        const std::uint8_t* const flgs = flags_.data();
        const AtrousGeom* const geoms = geom_.data();
        const float* const gzs = grad_z_.data();
        const float* const svars = smooth_var_.data();
        const HistoryPixel* const acc = accum_.data();
        HistoryPixel* const nhist = next_hist_.data();

#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp parallel for schedule(static)
#endif
        for (int y = 0; y < h; ++y) {
            const size_t row_i = static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) {
                const size_t i = row_i + x;
                const std::int16_t mid = mids[i];
                const AtrousColor cc = src_col[i];
                if (mid < 0 || (flgs[i] & 2u)) {
                    dst_col[i] = cc;
                    dst_var[i] = src_var[i];
                    if (write_history) {
                        HistoryPixel hp = acc[i];
                        hp.r = cc.r; hp.g = cc.g; hp.b = cc.b;
                        nhist[i] = hp;
                    }
                    continue;
                }
                const float sigma_l = 4.0f * std::sqrt(std::max(0.f, svars[i])) + 1.e-4f;
                const float inv_phi_l = ((flgs[i] & 1u) ? 1.f : 2.f) / sigma_l;
                const float gz = gzs[i];
                const AtrousGeom g = geoms[i];
                const float c_depth = g.depth;

                float sum_r = w0 * cc.r, sum_g = w0 * cc.g, sum_b = w0 * cc.b;
                float sum_v = (w0 * w0) * src_var[i];
                float sum_w = w0;

                if (mid == 0) {
                    // Fast path for flat felt plane: normal is identically (0,1,0), wn == 1.
                    for (int dy = -Radius; dy <= Radius; ++dy) {
                        const int ny = y + dy * step;
                        if (ny < 0 || ny >= h) continue;
                        const float ky = k1[std::abs(dy)];
                        const size_t n_row = static_cast<size_t>(ny) * w;
                        const int ady_s = std::abs(dy * step);
                        for (int dx = -Radius; dx <= Radius; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const int nx = x + dx * step;
                            if (nx < 0 || nx >= w) continue;
                            const size_t ni = n_row + nx;
                            if (mids[ni] != 0) continue;
                            const AtrousColor nc = src_col[ni];
                            const float z_denom = gz * float(std::abs(dx * step) + ady_s) + 1.e-4f;
                            const float expo = std::fabs(c_depth - geoms[ni].depth) / z_denom +
                                               std::fabs(cc.lum - nc.lum) * inv_phi_l;
                            if (expo >= 16.f) continue;
                            const float w_tap = (k1[std::abs(dx)] * ky) * fast_exp_neg(expo);
                            sum_r += w_tap * nc.r;
                            sum_g += w_tap * nc.g;
                            sum_b += w_tap * nc.b;
                            sum_v += (w_tap * w_tap) * src_var[ni];
                            sum_w += w_tap;
                        }
                    }
                } else {
                    for (int dy = -Radius; dy <= Radius; ++dy) {
                        const int ny = y + dy * step;
                        if (ny < 0 || ny >= h) continue;
                        const float ky = k1[std::abs(dy)];
                        const size_t n_row = static_cast<size_t>(ny) * w;
                        const int ady_s = std::abs(dy * step);
                        for (int dx = -Radius; dx <= Radius; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const int nx = x + dx * step;
                            if (nx < 0 || nx >= w) continue;
                            const size_t ni = n_row + nx;
                            if (mids[ni] != mid) continue;
                            const AtrousGeom ng = geoms[ni];
                            const float ndot = g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz;
                            if (ndot < 0.80f) continue;
                            const float wn = pow128(ndot);
                            const AtrousColor nc = src_col[ni];
                            const float z_denom = gz * float(std::abs(dx * step) + ady_s) + 1.e-4f;
                            const float expo = std::fabs(c_depth - ng.depth) / z_denom +
                                               std::fabs(cc.lum - nc.lum) * inv_phi_l;
                            if (expo >= 16.f) continue;
                            const float w_tap = (k1[std::abs(dx)] * ky) * wn * fast_exp_neg(expo);
                            sum_r += w_tap * nc.r;
                            sum_g += w_tap * nc.g;
                            sum_b += w_tap * nc.b;
                            sum_v += (w_tap * w_tap) * src_var[ni];
                            sum_w += w_tap;
                        }
                    }
                }
                const float inv_w = 1.f / sum_w;
                const float dr = sum_r * inv_w, dg = sum_g * inv_w, db = sum_b * inv_w;
                dst_col[i] = {dr, dg, db, luma(dr, dg, db)};
                dst_var[i] = sum_v * (inv_w * inv_w);
                if (write_history) {
                    HistoryPixel hp = acc[i];
                    hp.r = dr; hp.g = dg; hp.b = db;
                    nhist[i] = hp;
                }
            }
        }
    }

    int w_ = 0, h_ = 0;
    bool has_prev_ = false;
    std::vector<GBufferPixel> prev_gbuf_;
    std::vector<HistoryPixel> prev_hist_, next_hist_, accum_;
    std::vector<AtrousColor> ping_col_, pong_col_;
    std::vector<AtrousGeom> geom_;
    std::vector<std::int16_t> mesh_id_;
    std::vector<std::uint8_t> flags_;
    std::vector<float> grad_z_, irrad_, ping_var_, pong_var_, smooth_var_;
};

} // namespace acg_svgf

#endif // ACG_SVGF_H_INCLUDED

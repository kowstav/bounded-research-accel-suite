#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

// Human Round 3: SoA CSR grid with exact cell-AABB minimum squared-distance pruning
inline void nearest_neighbor_2d(
    int n_pts,
    const double* __restrict__ px,
    const double* __restrict__ py,
    int n_q,
    const double* __restrict__ qx,
    const double* __restrict__ qy,
    int* __restrict__ out_idx
) {
    double minx = px[0], maxx = px[0], miny = py[0], maxy = py[0];
    for (int i = 1; i < n_pts; ++i) {
        if (px[i] < minx) minx = px[i];
        if (px[i] > maxx) maxx = px[i];
        if (py[i] < miny) miny = py[i];
        if (py[i] > maxy) maxy = py[i];
    }
    const int G = std::max(16, std::min(160, static_cast<int>(std::sqrt(static_cast<double>(n_pts)) * 1.1)));
    const double wx = std::max(1e-9, maxx - minx);
    const double wy = std::max(1e-9, maxy - miny);
    const double inv_dx = static_cast<double>(G) / wx;
    const double inv_dy = static_cast<double>(G) / wy;
    const double cell_x = wx / static_cast<double>(G);
    const double cell_y = wy / static_cast<double>(G);

    auto cell_of = [&](double x, double y, int& cx, int& cy) {
        cx = std::clamp(static_cast<int>((x - minx) * inv_dx), 0, G - 1);
        cy = std::clamp(static_cast<int>((y - miny) * inv_dy), 0, G - 1);
    };

    std::vector<int> head(G * G + 1, 0);
    for (int i = 0; i < n_pts; ++i) {
        int cx, cy; cell_of(px[i], py[i], cx, cy);
        head[cy * G + cx + 1]++;
    }
    for (int c = 1; c <= G * G; ++c) head[c] += head[c - 1];
    std::vector<int> cursor = head;
    std::vector<double> gx(n_pts), gy(n_pts);
    std::vector<int> gidx(n_pts);
    for (int i = 0; i < n_pts; ++i) {
        int cx, cy; cell_of(px[i], py[i], cx, cy);
        const int pos = cursor[cy * G + cx]++;
        gx[pos] = px[i];
        gy[pos] = py[i];
        gidx[pos] = i;
    }

    for (int q = 0; q < n_q; ++q) {
        const double x = qx[q], y = qy[q];
        int qcx, qcy; cell_of(x, y, qcx, qcy);
        double best_d2 = 1e300;
        int best_i = 0;
        const double min_cell = std::min(cell_x, cell_y);
        for (int r = 0; r < G; ++r) {
            const int x0 = std::max(0, qcx - r), x1 = std::min(G - 1, qcx + r);
            const int y0 = std::max(0, qcy - r), y1 = std::min(G - 1, qcy + r);
            for (int cy = y0; cy <= y1; ++cy) {
                const double cy_lo = miny + cy * cell_y;
                const double cy_hi = cy_lo + cell_y;
                const double d_y = (y < cy_lo) ? (cy_lo - y) : ((y > cy_hi) ? (y - cy_hi) : 0.0);
                const double dy2_min = d_y * d_y;
                if (dy2_min >= best_d2) continue;
                for (int cx = x0; cx <= x1; ++cx) {
                    if (r > 0 && cx > x0 && cx < x1 && cy > y0 && cy < y1) continue;
                    const double cx_lo = minx + cx * cell_x;
                    const double cx_hi = cx_lo + cell_x;
                    const double d_x = (x < cx_lo) ? (cx_lo - x) : ((x > cx_hi) ? (x - cx_hi) : 0.0);
                    if (d_x * d_x + dy2_min >= best_d2) continue;
                    const int cell = cy * G + cx;
                    for (int k = head[cell]; k < head[cell + 1]; ++k) {
                        const double dx = gx[k] - x;
                        const double dy = gy[k] - y;
                        const double d2 = dx * dx + dy * dy;
                        if (d2 < best_d2) { best_d2 = d2; best_i = gidx[k]; }
                    }
                }
            }
            const double min_ring_d = std::max(0.0, static_cast<double>(r) - 1.0) * min_cell;
            if (r > 0 && min_ring_d * min_ring_d >= best_d2) break;
        }
        out_idx[q] = best_i;
    }
}

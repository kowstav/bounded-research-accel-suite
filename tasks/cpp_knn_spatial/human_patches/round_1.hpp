#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

// Human Round 1: Sort points by x + binary search window with dx^2 pruning
inline void nearest_neighbor_2d(
    int n_pts,
    const double* __restrict__ px,
    const double* __restrict__ py,
    int n_q,
    const double* __restrict__ qx,
    const double* __restrict__ qy,
    int* __restrict__ out_idx
) {
    struct Pt { double x, y; int id; };
    std::vector<Pt> pts(n_pts);
    for (int i = 0; i < n_pts; ++i) pts[i] = {px[i], py[i], i};
    std::sort(pts.begin(), pts.end(), [](const Pt& a, const Pt& b) { return a.x < b.x; });

    std::vector<double> xs(n_pts);
    for (int i = 0; i < n_pts; ++i) xs[i] = pts[i].x;

    for (int q = 0; q < n_q; ++q) {
        const double x = qx[q], y = qy[q];
        int mid = static_cast<int>(std::lower_bound(xs.begin(), xs.end(), x) - xs.begin());
        double best_d2 = 1e300;
        int best_i = pts[0].id;

        for (int i = mid; i < n_pts; ++i) {
            const double dx = pts[i].x - x;
            if (dx * dx >= best_d2) break;
            const double dy = pts[i].y - y;
            const double d2 = dx * dx + dy * dy;
            if (d2 < best_d2) { best_d2 = d2; best_i = pts[i].id; }
        }
        for (int i = mid - 1; i >= 0; --i) {
            const double dx = x - pts[i].x;
            if (dx * dx >= best_d2) break;
            const double dy = pts[i].y - y;
            const double d2 = dx * dx + dy * dy;
            if (d2 < best_d2) { best_d2 = d2; best_i = pts[i].id; }
        }
        out_idx[q] = best_i;
    }
}

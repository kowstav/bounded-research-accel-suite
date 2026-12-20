#pragma once

// Baseline brute-force 2D exact nearest-neighbor search: O(n_pts * n_q).
// Signature MUST remain unchanged.
inline void nearest_neighbor_2d(
    int n_pts,
    const double* px,
    const double* py,
    int n_q,
    const double* qx,
    const double* qy,
    int* out_idx
) {
    for (int q = 0; q < n_q; ++q) {
        const double x = qx[q];
        const double y = qy[q];
        double best_d2 = 1e300;
        int best_i = 0;
        for (int i = 0; i < n_pts; ++i) {
            const double dx = px[i] - x;
            const double dy = py[i] - y;
            const double d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_i = i;
            }
        }
        out_idx[q] = best_i;
    }
}

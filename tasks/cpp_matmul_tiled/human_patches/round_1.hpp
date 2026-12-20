#pragma once

// Human Round 1: i-k-j loop interchange + __restrict__ for contiguous row streaming
inline void matmul_f64(
    int n,
    const double* __restrict__ A,
    const double* __restrict__ B,
    double* __restrict__ C
) {
    for (int i = 0; i < n; ++i) {
        double* __restrict__ c_row = C + i * n;
        for (int j = 0; j < n; ++j) c_row[j] = 0.0;
        for (int k = 0; k < n; ++k) {
            const double a_ik = A[i * n + k];
            const double* __restrict__ b_row = B + k * n;
            for (int j = 0; j < n; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

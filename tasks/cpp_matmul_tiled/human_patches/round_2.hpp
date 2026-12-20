#pragma once
#include <algorithm>

// Human Round 2: 32x32 cache blocking with i-k-j ordering
inline void matmul_f64(
    int n,
    const double* __restrict__ A,
    const double* __restrict__ B,
    double* __restrict__ C
) {
    for (int i = 0; i < n * n; ++i) C[i] = 0.0;
    constexpr int BS = 32;
    for (int bi = 0; bi < n; bi += BS) {
        const int i_end = std::min(bi + BS, n);
        for (int bk = 0; bk < n; bk += BS) {
            const int k_end = std::min(bk + BS, n);
            for (int bj = 0; bj < n; bj += BS) {
                const int j_end = std::min(bj + BS, n);
                for (int i = bi; i < i_end; ++i) {
                    double* __restrict__ c_row = C + i * n;
                    for (int k = bk; k < k_end; ++k) {
                        const double a_ik = A[i * n + k];
                        const double* __restrict__ b_row = B + k * n;
                        for (int j = bj; j < j_end; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

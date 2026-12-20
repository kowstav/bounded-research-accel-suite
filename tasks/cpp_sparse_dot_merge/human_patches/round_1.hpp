#pragma once

// Human Round 1: Sorted two-pointer merge scan O(La + Lb)
inline void batch_sparse_dot(
    int n_pairs,
    const int* __restrict__ a_ptr,
    const int* __restrict__ a_idx,
    const double* __restrict__ a_val,
    const int* __restrict__ b_ptr,
    const int* __restrict__ b_idx,
    const double* __restrict__ b_val,
    double* __restrict__ out
) {
    for (int p = 0; p < n_pairs; ++p) {
        int i = a_ptr[p], ei = a_ptr[p + 1];
        int j = b_ptr[p], ej = b_ptr[p + 1];
        double sum = 0.0;
        while (i < ei && j < ej) {
            const int ai = a_idx[i];
            const int bj = b_idx[j];
            if (ai == bj) {
                sum += a_val[i] * b_val[j];
                ++i; ++j;
            } else if (ai < bj) {
                ++i;
            } else {
                ++j;
            }
        }
        out[p] = sum;
    }
}

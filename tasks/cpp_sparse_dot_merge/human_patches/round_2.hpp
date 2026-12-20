#pragma once

// Human Round 2: Branch-minimal two-pointer merge with pointer increments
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
        const int pa = a_ptr[p], ea = a_ptr[p + 1];
        const int pb = b_ptr[p], eb = b_ptr[p + 1];
        int i = pa, j = pb;
        double sum = 0.0;
        while (i < ea && j < eb) {
            const int ai = a_idx[i];
            const int bj = b_idx[j];
            sum += (ai == bj) ? (a_val[i] * b_val[j]) : 0.0;
            i += (ai <= bj);
            j += (bj <= ai);
        }
        out[p] = sum;
    }
}

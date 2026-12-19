#pragma once

// Human Round 1: __restrict__ qualifiers + 4-way unrolled inner accumulation
inline void spmv_csr(
    int n_rows,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ values,
    const double* __restrict__ x,
    double* __restrict__ y
) {
    for (int i = 0; i < n_rows; ++i) {
        const int start = row_ptr[i];
        const int end = row_ptr[i + 1];
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        int idx = start;
        for (; idx + 3 < end; idx += 4) {
            s0 += values[idx]     * x[col_idx[idx]];
            s1 += values[idx + 1] * x[col_idx[idx + 1]];
            s2 += values[idx + 2] * x[col_idx[idx + 2]];
            s3 += values[idx + 3] * x[col_idx[idx + 3]];
        }
        double sum = (s0 + s1) + (s2 + s3);
        for (; idx < end; ++idx) {
            sum += values[idx] * x[col_idx[idx]];
        }
        y[i] = sum;
    }
}

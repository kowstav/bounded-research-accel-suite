#pragma once

// Human Round 2: __restrict__ + 2-row ILP + software prefetching on x/col_idx
inline void spmv_csr(
    int n_rows,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ values,
    const double* __restrict__ x,
    double* __restrict__ y
) {
    int i = 0;
    for (; i + 1 < n_rows; i += 2) {
        const int s0 = row_ptr[i];
        const int e0 = row_ptr[i + 1];
        const int e1 = row_ptr[i + 2];
        double sum0 = 0.0, sum1 = 0.0;
        int p0 = s0;
        int p1 = e0;
        while (p0 + 3 < e0) {
            if (p0 + 8 < e0) {
                __builtin_prefetch(&x[col_idx[p0 + 8]], 0, 1);
            }
            double a0 = values[p0] * x[col_idx[p0]];
            double a1 = values[p0 + 1] * x[col_idx[p0 + 1]];
            double a2 = values[p0 + 2] * x[col_idx[p0 + 2]];
            double a3 = values[p0 + 3] * x[col_idx[p0 + 3]];
            sum0 += (a0 + a1) + (a2 + a3);
            p0 += 4;
        }
        while (p0 < e0) {
            sum0 += values[p0] * x[col_idx[p0]];
            ++p0;
        }
        while (p1 + 3 < e1) {
            if (p1 + 8 < e1) {
                __builtin_prefetch(&x[col_idx[p1 + 8]], 0, 1);
            }
            double b0 = values[p1] * x[col_idx[p1]];
            double b1 = values[p1 + 1] * x[col_idx[p1 + 1]];
            double b2 = values[p1 + 2] * x[col_idx[p1 + 2]];
            double b3 = values[p1 + 3] * x[col_idx[p1 + 3]];
            sum1 += (b0 + b1) + (b2 + b3);
            p1 += 4;
        }
        while (p1 < e1) {
            sum1 += values[p1] * x[col_idx[p1]];
            ++p1;
        }
        y[i] = sum0;
        y[i + 1] = sum1;
    }
    for (; i < n_rows; ++i) {
        double sum = 0.0;
        for (int idx = row_ptr[i]; idx < row_ptr[i + 1]; ++idx) {
            sum += values[idx] * x[col_idx[idx]];
        }
        y[i] = sum;
    }
}

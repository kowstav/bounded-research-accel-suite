#pragma once

// Human Round 3: Adaptive short/long row dispatch, 8-way accumulator unroll, prefetching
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
        const int len = end - start;
        const int* __restrict__ cols = col_idx + start;
        const double* __restrict__ vals = values + start;

        if (len >= 32) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
            int k = 0;
            for (; k + 7 < len; k += 8) {
                if (k + 24 < len) {
                    __builtin_prefetch(cols + k + 24, 0, 0);
                    __builtin_prefetch(vals + k + 24, 0, 0);
                    __builtin_prefetch(x + cols[k + 16], 0, 1);
                }
                s0 += vals[k]     * x[cols[k]];
                s1 += vals[k + 1] * x[cols[k + 1]];
                s2 += vals[k + 2] * x[cols[k + 2]];
                s3 += vals[k + 3] * x[cols[k + 3]];
                s4 += vals[k + 4] * x[cols[k + 4]];
                s5 += vals[k + 5] * x[cols[k + 5]];
                s6 += vals[k + 6] * x[cols[k + 6]];
                s7 += vals[k + 7] * x[cols[k + 7]];
            }
            double sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
            for (; k < len; ++k) {
                sum += vals[k] * x[cols[k]];
            }
            y[i] = sum;
        } else {
            double s0 = 0.0, s1 = 0.0;
            int k = 0;
            for (; k + 3 < len; k += 4) {
                s0 += vals[k] * x[cols[k]] + vals[k + 1] * x[cols[k + 1]];
                s1 += vals[k + 2] * x[cols[k + 2]] + vals[k + 3] * x[cols[k + 3]];
            }
            double sum = s0 + s1;
            for (; k < len; ++k) {
                sum += vals[k] * x[cols[k]];
            }
            y[i] = sum;
        }
    }
}

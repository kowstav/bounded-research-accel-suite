#pragma once

// Baseline scalar CSR Sparse Matrix-Vector Multiplication: y = A * x
// Signature MUST remain unchanged.
inline void spmv_csr(
    int n_rows,
    const int* row_ptr,
    const int* col_idx,
    const double* values,
    const double* x,
    double* y
) {
    for (int i = 0; i < n_rows; ++i) {
        double sum = 0.0;
        for (int idx = row_ptr[i]; idx < row_ptr[i + 1]; ++idx) {
            sum += values[idx] * x[col_idx[idx]];
        }
        y[i] = sum;
    }
}

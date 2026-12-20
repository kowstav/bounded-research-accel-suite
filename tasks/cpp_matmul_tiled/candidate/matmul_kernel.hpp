#pragma once

// Baseline naive i-j-k row-major dense FP64 matrix multiplication: C = A * B
// Signature MUST remain unchanged.
inline void matmul_f64(int n, const double* A, const double* B, double* C) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) {
                sum += A[i * n + k] * B[k * n + j];
            }
            C[i * n + j] = sum;
        }
    }
}

#pragma once

// Baseline O(La * Lb) nested loop batch sparse dot product (sorted indices).
// Signature MUST remain unchanged.
inline void batch_sparse_dot(
    int n_pairs,
    const int* a_ptr,
    const int* a_idx,
    const double* a_val,
    const int* b_ptr,
    const int* b_idx,
    const double* b_val,
    double* out
) {
    for (int p = 0; p < n_pairs; ++p) {
        double sum = 0.0;
        for (int i = a_ptr[p]; i < a_ptr[p + 1]; ++i) {
            const int ai = a_idx[i];
            const double av = a_val[i];
            for (int j = b_ptr[p]; j < b_ptr[p + 1]; ++j) {
                if (b_idx[j] == ai) {
                    sum += av * b_val[j];
                    break;
                }
            }
        }
        out[p] = sum;
    }
}

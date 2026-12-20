#pragma once
#include <algorithm>

// Human Round 3: Adaptive galloping (exponential + binary) search on skewed lengths
inline int gallop_lower_bound(const int* __restrict__ arr, int lo, int hi, int target) {
    if (lo >= hi || arr[lo] >= target) return lo;
    int step = 1;
    int cur = lo;
    while (cur + step < hi && arr[cur + step] < target) {
        cur += step;
        step <<= 1;
    }
    int left = cur + 1;
    int right = (cur + step < hi) ? (cur + step + 1) : hi;
    while (left < right) {
        int mid = left + ((right - left) >> 1);
        if (arr[mid] < target) left = mid + 1;
        else right = mid;
    }
    return left;
}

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
        int pa = a_ptr[p], ea = a_ptr[p + 1];
        int pb = b_ptr[p], eb = b_ptr[p + 1];
        int la = ea - pa, lb = eb - pb;
        if (la == 0 || lb == 0) { out[p] = 0.0; continue; }

        const int* sa = a_idx; const double* va = a_val;
        const int* lg = b_idx; const double* vl = b_val;
        int i = pa, ei = ea, j = pb, ej = eb;
        if (la > lb) {
            std::swap(la, lb);
            sa = b_idx; va = b_val; i = pb; ei = eb;
            lg = a_idx; vl = a_val; j = pa; ej = ea;
        }
        double sum = 0.0;
        if (lb > 4 * la) {
            while (i < ei && j < ej) {
                const int target = sa[i];
                j = gallop_lower_bound(lg, j, ej, target);
                if (j < ej && lg[j] == target) {
                    sum += va[i] * vl[j];
                    ++j;
                }
                ++i;
            }
        } else {
            while (i < ei && j < ej) {
                const int ai = sa[i], bj = lg[j];
                sum += (ai == bj) ? (va[i] * vl[j]) : 0.0;
                i += (ai <= bj);
                j += (bj <= ai);
            }
        }
        out[p] = sum;
    }
}

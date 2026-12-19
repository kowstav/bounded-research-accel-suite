#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "spmv_kernel.hpp"

struct CSRMatrix {
    std::string name;
    int n_rows;
    int n_cols;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> values;
};

static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rand_double(uint64_t& state, double lo, double hi) {
    double u = static_cast<double>(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * u;
}

static CSRMatrix make_banded(const std::string& name, int n, int half_bw, uint64_t seed) {
    CSRMatrix m;
    m.name = name;
    m.n_rows = n;
    m.n_cols = n;
    m.row_ptr.resize(n + 1, 0);
    uint64_t rng = seed;
    for (int i = 0; i < n; ++i) {
        int lo = std::max(0, i - half_bw);
        int hi = std::min(n - 1, i + half_bw);
        for (int j = lo; j <= hi; ++j) {
            m.col_idx.push_back(j);
            m.values.push_back(rand_double(rng, -1.0, 1.0));
        }
        m.row_ptr[i + 1] = static_cast<int>(m.col_idx.size());
    }
    return m;
}

static CSRMatrix make_powerlaw(const std::string& name, int n, int base_nnz, int hub_mod, int hub_nnz, uint64_t seed) {
    CSRMatrix m;
    m.name = name;
    m.n_rows = n;
    m.n_cols = n;
    m.row_ptr.resize(n + 1, 0);
    uint64_t rng = seed;
    std::vector<int> cols;
    for (int i = 0; i < n; ++i) {
        int k = (i % hub_mod == 0) ? hub_nnz : (base_nnz + static_cast<int>(splitmix64(rng) % 7));
        k = std::min(k, n);
        cols.clear();
        cols.push_back(i);
        while (static_cast<int>(cols.size()) < k) {
            cols.push_back(static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(n)));
        }
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        for (int c : cols) {
            m.col_idx.push_back(c);
            m.values.push_back(rand_double(rng, -0.5, 0.5));
        }
        m.row_ptr[i + 1] = static_cast<int>(m.col_idx.size());
    }
    return m;
}

static CSRMatrix make_stencil_3d(const std::string& name, int dim, uint64_t seed) {
    int n = dim * dim * dim;
    CSRMatrix m;
    m.name = name;
    m.n_rows = n;
    m.n_cols = n;
    m.row_ptr.resize(n + 1, 0);
    uint64_t rng = seed;
    std::vector<int> cols;
    for (int z = 0; z < dim; ++z) {
        for (int y = 0; y < dim; ++y) {
            for (int x = 0; x < dim; ++x) {
                int i = (z * dim + y) * dim + x;
                cols.clear();
                cols.push_back(i);
                if (x > 0) cols.push_back(i - 1);
                if (x + 1 < dim) cols.push_back(i + 1);
                if (y > 0) cols.push_back(i - dim);
                if (y + 1 < dim) cols.push_back(i + dim);
                if (z > 0) cols.push_back(i - dim * dim);
                if (z + 1 < dim) cols.push_back(i + dim * dim);
                std::sort(cols.begin(), cols.end());
                for (int c : cols) {
                    m.col_idx.push_back(c);
                    m.values.push_back(c == i ? 6.0 + rand_double(rng, 0.0, 0.25) : -1.0);
                }
                m.row_ptr[i + 1] = static_cast<int>(m.col_idx.size());
            }
        }
    }
    return m;
}

static CSRMatrix make_block_sparse(const std::string& name, int n_blocks, int bsz, int diag_span, uint64_t seed) {
    int n = n_blocks * bsz;
    CSRMatrix m;
    m.name = name;
    m.n_rows = n;
    m.n_cols = n;
    m.row_ptr.resize(n + 1, 0);
    uint64_t rng = seed;
    for (int br = 0; br < n_blocks; ++br) {
        for (int lr = 0; lr < bsz; ++lr) {
            int row = br * bsz + lr;
            int blo = std::max(0, br - diag_span);
            int bhi = std::min(n_blocks - 1, br + diag_span);
            for (int bc = blo; bc <= bhi; ++bc) {
                for (int lc = 0; lc < bsz; ++lc) {
                    m.col_idx.push_back(bc * bsz + lc);
                    m.values.push_back(rand_double(rng, -0.8, 0.8));
                }
            }
            m.row_ptr[row + 1] = static_cast<int>(m.col_idx.size());
        }
    }
    return m;
}

// Kahan-compensated FP64 reference oracle
static void spmv_ref_kahan(const CSRMatrix& m, const std::vector<double>& x, std::vector<double>& y) {
    y.assign(m.n_rows, 0.0);
    for (int i = 0; i < m.n_rows; ++i) {
        double sum = 0.0;
        double c = 0.0;
        for (int idx = m.row_ptr[i]; idx < m.row_ptr[i + 1]; ++idx) {
            double prod = m.values[idx] * x[m.col_idx[idx]];
            double t = sum + prod;
            if (std::fabs(sum) >= std::fabs(prod)) {
                c += (sum - t) + prod;
            } else {
                c += (prod - t) + sum;
            }
            sum = t;
        }
        y[i] = sum + c;
    }
}

int main(int argc, char** argv) {
    std::string suite = "public";
    if (argc >= 3 && std::string(argv[1]) == "--suite") {
        suite = argv[2];
    }

    std::vector<CSRMatrix> matrices;
    if (suite == "heldout") {
        matrices.push_back(make_banded("h_banded_32k", 32768, 12, 0xA101ULL));
        matrices.push_back(make_powerlaw("h_hub_32k", 32768, 14, 17, 256, 0xA202ULL));
        matrices.push_back(make_stencil_3d("h_stencil3d_32", 32, 0xA303ULL));
        matrices.push_back(make_block_sparse("h_block_4096x8", 4096, 8, 1, 0xA404ULL));
    } else {
        matrices.push_back(make_banded("p_banded_16k", 16384, 10, 0xB101ULL));
        matrices.push_back(make_powerlaw("p_powerlaw_16k", 16384, 12, 23, 192, 0xB202ULL));
        matrices.push_back(make_stencil_3d("p_stencil3d_26", 26, 0xB303ULL));
        matrices.push_back(make_block_sparse("p_block_2048x8", 2048, 8, 1, 0xB404ULL));
    }

    double max_abs_err = 0.0;
    double max_rel_l2_err = 0.0;
    double sum_gflops = 0.0;
    bool all_valid = true;

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\"suite\":\"" << suite << "\",\"per_instance\":[";

    for (size_t mi = 0; mi < matrices.size(); ++mi) {
        const auto& m = matrices[mi];
        uint64_t rng = 0xC0DE0000ULL + mi * 997ULL;
        std::vector<double> x(m.n_cols), x2(m.n_cols), y(m.n_rows, 0.0), yref(m.n_rows, 0.0);
        for (int j = 0; j < m.n_cols; ++j) {
            x[j] = rand_double(rng, -2.0, 2.0);
            x2[j] = rand_double(rng, -1.5, 1.5);
        }

        // Verify on two distinct input vectors to defeat result caching
        for (int v = 0; v < 2; ++v) {
            const auto& vec = (v == 0) ? x : x2;
            spmv_ref_kahan(m, vec, yref);
            std::fill(y.begin(), y.end(), -999.0);
            spmv_csr(m.n_rows, m.row_ptr.data(), m.col_idx.data(), m.values.data(), vec.data(), y.data());

            double diff2 = 0.0;
            double ref2 = 0.0;
            for (int i = 0; i < m.n_rows; ++i) {
                if (!std::isfinite(y[i])) {
                    all_valid = false;
                }
                double d = std::fabs(y[i] - yref[i]);
                max_abs_err = std::max(max_abs_err, d);
                diff2 += d * d;
                ref2 += yref[i] * yref[i];
            }
            double rel_l2 = std::sqrt(diff2) / std::max(1e-30, std::sqrt(ref2));
            max_rel_l2_err = std::max(max_rel_l2_err, rel_l2);
            if (max_abs_err > 1e-10 || max_rel_l2_err > 1e-11) {
                all_valid = false;
            }
        }

        // Warmup
        for (int w = 0; w < 3; ++w) {
            spmv_csr(m.n_rows, m.row_ptr.data(), m.col_idx.data(), m.values.data(), x.data(), y.data());
        }

        // Timed iterations (median GFLOP/s across 15 runs with perturbed x[0])
        const int iters = 15;
        std::vector<double> times_s;
        times_s.reserve(iters);
        double sink = 0.0;
        for (int t = 0; t < iters; ++t) {
            x[t % m.n_cols] += 1e-7 * static_cast<double>(t + 1);
            auto t0 = std::chrono::steady_clock::now();
            spmv_csr(m.n_rows, m.row_ptr.data(), m.col_idx.data(), m.values.data(), x.data(), y.data());
            auto t1 = std::chrono::steady_clock::now();
            sink += y[(t * 17) % m.n_rows];
            double sec = std::chrono::duration<double>(t1 - t0).count();
            times_s.push_back(std::max(sec, 1e-9));
        }
        std::sort(times_s.begin(), times_s.end());
        double med_s = times_s[iters / 2];
        double nnz = static_cast<double>(m.values.size());
        double gflops = (2.0 * nnz) / (med_s * 1e9);
        if (sink == 1.23456789012345e-300) {
            std::cerr << sink;
        }
        sum_gflops += gflops;
        if (mi > 0) std::cout << ",";
        std::cout << "{\"name\":\"" << m.name << "\",\"n_rows\":" << m.n_rows
                  << ",\"nnz\":" << static_cast<long long>(nnz)
                  << ",\"median_ms\":" << (med_s * 1000.0)
                  << ",\"gflops\":" << gflops << "}";
    }

    double mean_gflops = sum_gflops / static_cast<double>(matrices.size());
    std::cout << "],\"valid\":" << (all_valid ? "true" : "false")
              << ",\"max_abs_err\":" << std::scientific << max_abs_err
              << ",\"rel_l2_err\":" << max_rel_l2_err
              << std::fixed << ",\"mean_gflops\":" << mean_gflops << "}\n";
    return all_valid ? 0 : 2;
}

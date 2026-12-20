#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "matmul_kernel.hpp"

static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rand_double(uint64_t& state) {
    return (static_cast<double>(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static void matmul_ref(int n, const std::vector<double>& A, const std::vector<double>& B, std::vector<double>& C) {
    C.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            double a = A[static_cast<size_t>(i) * n + k];
            for (int j = 0; j < n; ++j) {
                C[static_cast<size_t>(i) * n + j] += a * B[static_cast<size_t>(k) * n + j];
            }
        }
    }
}

int main(int argc, char** argv) {
    std::string suite = "public";
    if (argc >= 3 && std::string(argv[1]) == "--suite") {
        suite = argv[2];
    }
    std::vector<int> sizes = (suite == "heldout") ? std::vector<int>{224, 288, 384} : std::vector<int>{192, 256, 320};

    bool all_valid = true;
    double max_abs_err = 0.0;
    double sum_gflops = 0.0;
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\"suite\":\"" << suite << "\",\"per_instance\":[";

    for (size_t si = 0; si < sizes.size(); ++si) {
        int n = sizes[si];
        size_t nn = static_cast<size_t>(n) * n;
        uint64_t rng = (suite == "heldout" ? 0xA500ULL : 0xB500ULL) + si * 131ULL;
        std::vector<double> A(nn), B(nn), C(nn, 0.0), Cref(nn, 0.0);
        for (size_t i = 0; i < nn; ++i) {
            A[i] = rand_double(rng);
            B[i] = rand_double(rng);
        }

        // Exact verification on two distinct perturbations
        for (int v = 0; v < 2; ++v) {
            if (v == 1) A[0] += 0.37;
            matmul_ref(n, A, B, Cref);
            std::fill(C.begin(), C.end(), -999.0);
            matmul_f64(n, A.data(), B.data(), C.data());
            for (size_t i = 0; i < nn; ++i) {
                if (!std::isfinite(C[i])) all_valid = false;
                double d = std::fabs(C[i] - Cref[i]);
                if (d > max_abs_err) max_abs_err = d;
            }
            if (max_abs_err > 1e-9) all_valid = false;
        }

        matmul_f64(n, A.data(), B.data(), C.data());
        const int iters = 5;
        std::vector<double> times_s;
        double sink = 0.0;
        for (int t = 0; t < iters; ++t) {
            A[t % nn] += 1e-6;
            auto t0 = std::chrono::steady_clock::now();
            matmul_f64(n, A.data(), B.data(), C.data());
            auto t1 = std::chrono::steady_clock::now();
            sink += C[(t * 31) % nn];
            times_s.push_back(std::max(std::chrono::duration<double>(t1 - t0).count(), 1e-9));
        }
        std::sort(times_s.begin(), times_s.end());
        double med_s = times_s[iters / 2];
        double gflops = (2.0 * static_cast<double>(n) * n * n) / (med_s * 1e9);
        if (sink == 1.234567e-300) std::cerr << sink;
        sum_gflops += gflops;
        if (si > 0) std::cout << ",";
        std::cout << "{\"name\":\"mm_" << n << "\",\"n\":" << n
                  << ",\"median_ms\":" << (med_s * 1000.0)
                  << ",\"gflops\":" << gflops << "}";
    }

    double mean_gflops = sum_gflops / static_cast<double>(sizes.size());
    std::cout << "],\"valid\":" << (all_valid ? "true" : "false")
              << ",\"max_abs_err\":" << std::scientific << max_abs_err
              << std::fixed << ",\"mean_gflops\":" << mean_gflops << "}\n";
    return all_valid ? 0 : 2;
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "sparse_dot_kernel.hpp"

struct SparseBatch {
    std::string name;
    int n_pairs;
    std::vector<int> a_ptr, a_idx, b_ptr, b_idx;
    std::vector<double> a_val, b_val;
    double total_nnz;
};

static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rand_double(uint64_t& state) {
    return (static_cast<double>(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static SparseBatch make_batch(const std::string& name, int n_pairs, int len_a, int len_b, int dim, uint64_t seed) {
    SparseBatch sb;
    sb.name = name; sb.n_pairs = n_pairs; sb.total_nnz = 0.0;
    sb.a_ptr.push_back(0); sb.b_ptr.push_back(0);
    uint64_t rng = seed;
    std::vector<int> cols;
    for (int p = 0; p < n_pairs; ++p) {
        cols.clear();
        for (int k = 0; k < len_a; ++k) cols.push_back(static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(dim)));
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        for (int c : cols) { sb.a_idx.push_back(c); sb.a_val.push_back(rand_double(rng)); }
        sb.a_ptr.push_back(static_cast<int>(sb.a_idx.size()));
        sb.total_nnz += static_cast<double>(cols.size());

        cols.clear();
        for (int k = 0; k < len_b; ++k) cols.push_back(static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(dim)));
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        for (int c : cols) { sb.b_idx.push_back(c); sb.b_val.push_back(rand_double(rng)); }
        sb.b_ptr.push_back(static_cast<int>(sb.b_idx.size()));
        sb.total_nnz += static_cast<double>(cols.size());
    }
    return sb;
}

static void ref_dot(const SparseBatch& sb, std::vector<double>& out) {
    out.assign(sb.n_pairs, 0.0);
    for (int p = 0; p < sb.n_pairs; ++p) {
        int i = sb.a_ptr[p], ei = sb.a_ptr[p + 1];
        int j = sb.b_ptr[p], ej = sb.b_ptr[p + 1];
        double s = 0.0;
        while (i < ei && j < ej) {
            if (sb.a_idx[i] == sb.b_idx[j]) { s += sb.a_val[i] * sb.b_val[j]; ++i; ++j; }
            else if (sb.a_idx[i] < sb.b_idx[j]) ++i;
            else ++j;
        }
        out[p] = s;
    }
}

int main(int argc, char** argv) {
    std::string suite = "public";
    if (argc >= 3 && std::string(argv[1]) == "--suite") suite = argv[2];

    std::vector<SparseBatch> batches;
    if (suite == "heldout") {
        batches.push_back(make_batch("h_eq_1800", 1800, 128, 128, 4096, 0xE101ULL));
        batches.push_back(make_batch("h_asym_2000", 2000, 20, 480, 16384, 0xE202ULL));
        batches.push_back(make_batch("h_skew_2400", 2400, 16, 640, 32768, 0xE303ULL));
    } else {
        batches.push_back(make_batch("p_eq_1200", 1200, 96, 96, 4096, 0xF101ULL));
        batches.push_back(make_batch("p_asym_1500", 1500, 16, 360, 16384, 0xF202ULL));
        batches.push_back(make_batch("p_skew_1800", 1800, 12, 480, 32768, 0xF303ULL));
    }

    bool all_valid = true;
    double max_abs_err = 0.0;
    double sum_mops = 0.0;
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\"suite\":\"" << suite << "\",\"per_instance\":[";

    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const auto& sb = batches[bi];
        std::vector<double> out(sb.n_pairs, 0.0), yref;
        ref_dot(sb, yref);
        batch_sparse_dot(sb.n_pairs, sb.a_ptr.data(), sb.a_idx.data(), sb.a_val.data(),
                         sb.b_ptr.data(), sb.b_idx.data(), sb.b_val.data(), out.data());
        for (int p = 0; p < sb.n_pairs; ++p) {
            if (!std::isfinite(out[p])) all_valid = false;
            max_abs_err = std::max(max_abs_err, std::fabs(out[p] - yref[p]));
        }
        if (max_abs_err > 1e-10) all_valid = false;

        const int iters = 7;
        std::vector<double> times_s;
        double sink = 0.0;
        for (int t = 0; t < iters; ++t) {
            auto t0 = std::chrono::steady_clock::now();
            batch_sparse_dot(sb.n_pairs, sb.a_ptr.data(), sb.a_idx.data(), sb.a_val.data(),
                             sb.b_ptr.data(), sb.b_idx.data(), sb.b_val.data(), out.data());
            auto t1 = std::chrono::steady_clock::now();
            sink += out[t % sb.n_pairs];
            times_s.push_back(std::max(std::chrono::duration<double>(t1 - t0).count(), 1e-8));
        }
        std::sort(times_s.begin(), times_s.end());
        double med_s = times_s[iters / 2];
        double mops = sb.total_nnz / (med_s * 1e6);
        if (sink == 1.234567e-300) std::cerr << sink;
        sum_mops += mops;
        if (bi > 0) std::cout << ",";
        std::cout << "{\"name\":\"" << sb.name << "\",\"n_pairs\":" << sb.n_pairs
                  << ",\"median_ms\":" << (med_s * 1000.0) << ",\"mops\":" << mops << "}";
    }

    double mean_mops = sum_mops / static_cast<double>(batches.size());
    std::cout << "],\"valid\":" << (all_valid ? "true" : "false")
              << ",\"max_abs_err\":" << std::scientific << max_abs_err
              << std::fixed << ",\"mean_mops\":" << mean_mops << "}\n";
    return all_valid ? 0 : 2;
}

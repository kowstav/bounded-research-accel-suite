#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "knn_kernel.hpp"

struct Cloud {
    std::string name;
    std::vector<double> px, py, qx, qy;
};

static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rand01(uint64_t& state) {
    return static_cast<double>(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

static Cloud make_uniform(const std::string& name, int n, int q, uint64_t seed) {
    Cloud c;
    c.name = name;
    c.px.resize(n); c.py.resize(n); c.qx.resize(q); c.qy.resize(q);
    uint64_t rng = seed;
    for (int i = 0; i < n; ++i) { c.px[i] = rand01(rng) * 100.0; c.py[i] = rand01(rng) * 100.0; }
    for (int i = 0; i < q; ++i) { c.qx[i] = rand01(rng) * 100.0; c.qy[i] = rand01(rng) * 100.0; }
    return c;
}

static Cloud make_clustered(const std::string& name, int n, int q, int k, uint64_t seed) {
    Cloud c;
    c.name = name;
    c.px.resize(n); c.py.resize(n); c.qx.resize(q); c.qy.resize(q);
    uint64_t rng = seed;
    std::vector<double> cx(k), cy(k);
    for (int j = 0; j < k; ++j) { cx[j] = rand01(rng) * 100.0; cy[j] = rand01(rng) * 100.0; }
    for (int i = 0; i < n; ++i) {
        int j = i % k;
        c.px[i] = cx[j] + (rand01(rng) - 0.5) * 8.0;
        c.py[i] = cy[j] + (rand01(rng) - 0.5) * 8.0;
    }
    for (int i = 0; i < q; ++i) {
        int j = static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(k));
        c.qx[i] = cx[j] + (rand01(rng) - 0.5) * 10.0;
        c.qy[i] = cy[j] + (rand01(rng) - 0.5) * 10.0;
    }
    return c;
}

int main(int argc, char** argv) {
    std::string suite = "public";
    if (argc >= 3 && std::string(argv[1]) == "--suite") suite = argv[2];

    std::vector<Cloud> clouds;
    if (suite == "heldout") {
        clouds.push_back(make_uniform("h_u12k", 12000, 2000, 0xC101ULL));
        clouds.push_back(make_clustered("h_cl16k", 16000, 2000, 24, 0xC202ULL));
        clouds.push_back(make_uniform("h_u20k", 20000, 2000, 0xC303ULL));
    } else {
        clouds.push_back(make_uniform("p_u8k", 8000, 1500, 0xD101ULL));
        clouds.push_back(make_clustered("p_cl12k", 12000, 1500, 16, 0xD202ULL));
        clouds.push_back(make_uniform("p_u14k", 14000, 1500, 0xD303ULL));
    }

    bool all_valid = true;
    double sum_kqps = 0.0;
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\"suite\":\"" << suite << "\",\"per_instance\":[";

    for (size_t ci = 0; ci < clouds.size(); ++ci) {
        const auto& c = clouds[ci];
        int n = static_cast<int>(c.px.size());
        int q = static_cast<int>(c.qx.size());
        std::vector<int> out(q, -1);

        nearest_neighbor_2d(n, c.px.data(), c.py.data(), q, c.qx.data(), c.qy.data(), out.data());

        // Exact check on every 10th query (and endpoints)
        for (int qi = 0; qi < q; ++qi) {
            if (out[qi] < 0 || out[qi] >= n) { all_valid = false; break; }
            if (qi % 10 != 0 && qi != q - 1) continue;
            double dx = c.px[out[qi]] - c.qx[qi];
            double dy = c.py[out[qi]] - c.qy[qi];
            double got_d2 = dx * dx + dy * dy;
            double true_d2 = 1e300;
            for (int i = 0; i < n; ++i) {
                double ex = c.px[i] - c.qx[qi];
                double ey = c.py[i] - c.qy[qi];
                double d2 = ex * ex + ey * ey;
                if (d2 < true_d2) true_d2 = d2;
            }
            if (got_d2 > true_d2 + 1e-10) all_valid = false;
        }

        const int iters = 3;
        std::vector<double> times_s;
        int sink = 0;
        for (int t = 0; t < iters; ++t) {
            auto t0 = std::chrono::steady_clock::now();
            nearest_neighbor_2d(n, c.px.data(), c.py.data(), q, c.qx.data(), c.qy.data(), out.data());
            auto t1 = std::chrono::steady_clock::now();
            sink ^= out[t % q];
            times_s.push_back(std::max(std::chrono::duration<double>(t1 - t0).count(), 1e-7));
        }
        std::sort(times_s.begin(), times_s.end());
        double med_s = times_s[iters / 2];
        double kqps = (static_cast<double>(q) / med_s) / 1000.0;
        if (sink == -123456789) std::cerr << sink;
        sum_kqps += kqps;
        if (ci > 0) std::cout << ",";
        std::cout << "{\"name\":\"" << c.name << "\",\"n\":" << n << ",\"q\":" << q
                  << ",\"median_ms\":" << (med_s * 1000.0) << ",\"kqps\":" << kqps << "}";
    }

    double mean_kqps = sum_kqps / static_cast<double>(clouds.size());
    std::cout << "],\"valid\":" << (all_valid ? "true" : "false")
              << ",\"mean_kqps\":" << mean_kqps << "}\n";
    return all_valid ? 0 : 2;
}

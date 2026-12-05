// Microbenchmark: GFLOP/s for each kernel at several square sizes.
// Usage: bench_matmul [size ...]      (default: 256 512 1024)
// A matmul of n x n matrices does 2 * n^3 floating-point operations (one multiply + one add per term).

#include "matmul.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Kernel {
    std::string name;
    std::function<void(const float*, const float*, float*, int)> run;  // square n x n
};

// Best of `reps` runs after one warm-up run. Best-of is less noisy than the mean on a laptop.
double best_seconds(const Kernel& k, const std::vector<float>& A, const std::vector<float>& B,
                    std::vector<float>& C, int n, int reps) {
    k.run(A.data(), B.data(), C.data(), n);  // warm-up: page faults, caches, thread start-up
    double best = 1e300;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        k.run(A.data(), B.data(), C.data(), n);
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    return best;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> sizes;
    for (int i = 1; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
    if (sizes.empty()) sizes = {256, 512, 1024};

    const int threads = std::max(1u, std::thread::hardware_concurrency());
    const std::vector<Kernel> kernels = {
        {"naive", [](const float* A, const float* B, float* C, int n) {
             matmul_naive(A, B, C, n, n, n); }},
        {"naive_i_k_j", [](const float* A, const float* B, float* C, int n) {
             matmul_naive_i_k_j(A, B, C, n, n, n); }},
        {"regblock", [](const float* A, const float* B, float* C, int n) {
             matmul_regblock(A, B, C, n, n, n); }},
        {"tiled32",[](const float* A, const float* B, float* C, int n) {
             matmul_tiled(A, B, C, n, n, n, 32); }},
        {"tiled64", [](const float* A, const float* B, float* C, int n) {
             matmul_tiled(A, B, C, n, n, n, 64); }},
        {"tiled128", [](const float* A, const float* B, float* C, int n) {
             matmul_tiled(A, B, C, n, n, n, 128); }},
        {"tiled256", [](const float* A, const float* B, float* C, int n) {
             matmul_tiled(A, B, C, n, n, n, 256); }},
        {"threaded1", [](const float* A, const float* B, float* C, int n) {
             matmul_threaded(A, B, C, n, n, n, 1); }},
        {"threaded2", [](const float* A, const float* B, float* C, int n) {
             matmul_threaded(A, B, C, n, n, n, 2); }},
        {"threaded4", [](const float* A, const float* B, float* C, int n) {
             matmul_threaded(A, B, C, n, n, n, 4); }},
        {"threaded6", [](const float* A, const float* B, float* C, int n) {
             matmul_threaded(A, B, C, n, n, n, 6); }},
        {"threaded8", [](const float* A, const float* B, float* C, int n) {
             matmul_threaded(A, B, C, n, n, n, 8); }},
        {"threaded",[threads](const float* A, const float* B, float* C, int n) {
             matmul_threaded(A, B, C, n, n, n, threads); }},
    };

    std::printf("threads=%d\n%-12s %6s %10s %10s\n", threads, "kernel", "n", "ms", "GFLOP/s");
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int n : sizes) {
        std::vector<float> A(size_t(n) * n), B(size_t(n) * n), C(size_t(n) * n);
        for (auto& x : A) x = dist(rng);
        for (auto& x : B) x = dist(rng);
        for (const auto& k : kernels) {
            double s = best_seconds(k, A, B, C, n, 3);
            double gflops = 2.0 * n * double(n) * n / s / 1e9;
            std::printf("%-12s %6d %10.2f %10.2f\n", k.name.c_str(), n, s * 1e3, gflops);
        }
    }
    return 0;
}

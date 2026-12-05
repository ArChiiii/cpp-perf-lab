// Correctness test: every kernel is compared with a double-precision reference.
//
// Tolerance: a float dot product of length K has a worst-case rounding error of about
//   gamma_K * sum_k |A[i][k]| * |B[k][j]|,  gamma_K = K * eps / (1 - K * eps),  eps = FLT_EPSILON / 2.
// We allow 2 * gamma_K of that, so a correct kernel always passes and a wrong one fails.

#include "matmul.hpp"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

struct Shape { int M, N, K; };

struct Kernel {
    std::string name;
    std::function<void(const float*, const float*, float*, int, int, int)> run;
};

void reference(const std::vector<float>& A, const std::vector<float>& B,
               std::vector<double>& C, std::vector<double>& absC, int M, int N, int K) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double s = 0.0, a = 0.0;
            for (int k = 0; k < K; ++k) {
                double p = double(A[i * K + k]) * double(B[k * N + j]);
                s += p;
                a += std::fabs(p);
            }
            C[i * N + j] = s;
            absC[i * N + j] = a;
        }
}

bool check(const Kernel& kern, const Shape& s, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> A(s.M * s.K), B(s.K * s.N), C(s.M * s.N, 12345.0f);  // garbage in C on purpose
    for (auto& x : A) x = dist(rng);
    for (auto& x : B) x = dist(rng);

    std::vector<double> ref(s.M * s.N), absRef(s.M * s.N);
    reference(A, B, ref, absRef, s.M, s.N, s.K);
    kern.run(A.data(), B.data(), C.data(), s.M, s.N, s.K);

    const double u = FLT_EPSILON / 2.0;
    const double gamma = s.K * u / (1.0 - s.K * u);
    for (int idx = 0; idx < s.M * s.N; ++idx) {
        double err = std::fabs(double(C[idx]) - ref[idx]);
        double bound = 2.0 * gamma * absRef[idx] + 1e-30;
        if (!(err <= bound)) {  // also catches NaN
            std::printf("  FAIL %-8s M=%d N=%d K=%d at (%d,%d): got %g, want %g (err %.3g > bound %.3g)\n",
                        kern.name.c_str(), s.M, s.N, s.K, idx / s.N, idx % s.N,
                        C[idx], ref[idx], err, bound);
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    const std::vector<Kernel> kernels = {
        {"naive", [](const float* A, const float* B, float* C, int M, int N, int K) {
             matmul_naive(A, B, C, M, N, K); }},
        {"naive_i_k_j", [](const float* A, const float* B, float* C, int M, int N, int K) {
             matmul_naive_i_k_j(A, B, C, M, N, K); }},
        {"tiled", [](const float* A, const float* B, float* C, int M, int N, int K) {
             matmul_tiled(A, B, C, M, N, K, 32); }},
        {"threaded", [](const float* A, const float* B, float* C, int M, int N, int K) {
             matmul_threaded(A, B, C, M, N, K, 4); }},
        {"regblock", [](const float* A, const float* B, float* C, int M, int N, int K) {
             matmul_regblock(A, B, C, M, N, K); }},
    };
    // Odd and non-square shapes catch edge-of-tile and indexing bugs that square powers of 2 hide.
    const std::vector<Shape> shapes = {
        {1, 1, 1}, {1, 7, 3}, {7, 1, 5}, {13, 17, 19}, {64, 64, 64},
        {33, 65, 31}, {127, 129, 130}, {200, 96, 300}, {3, 5, 1000},
    };

    std::mt19937 rng(42);
    int failures = 0;
    for (const auto& k : kernels) {
        bool ok = true;
        for (const auto& s : shapes) ok = check(k, s, rng) && ok;
        std::printf("%-8s %s\n", k.name.c_str(), ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }
    return failures == 0 ? 0 : 1;
}

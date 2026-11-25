#include "matmul.hpp"
#include <algorithm>

void matmul_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    // i-j-k: inner loop walks B down a column (stride N) -> one useful float per cache line.
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

void matmul_naive_i_k_j(const float* A, const float* B, float* C, int M, int N, int K) {
    // i-k-j: A[i][k] is loop-invariant in the j loop; B and C are walked at stride 1.
    for (int i = 0; i < M; i++) {
        std::fill(C + i * N, C + (i + 1) * N, 0.0f);
        for (int k = 0; k < K; k++) {
            float a = A[i * K + k];
            for (int j = 0; j < N; j++) {
                C[i * N + j] += a * B[k * N + j];
            }
        }
    }
}

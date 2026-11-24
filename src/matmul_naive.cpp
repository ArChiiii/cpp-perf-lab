#include "matmul.hpp"

void matmul_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    // TODO(you): C[i][j] = sum over k of A[i][k] * B[k][j].
    // Once it passes the test, try swapping the loop order to i-k-j and benchmark both.
    // Be ready to explain why one order is several times faster (hint: how B is walked).
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
    return;
}
#include "matmul.hpp"
#include <algorithm>

void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K, int tile) {
    // Blocked i-j-k over tile x tile blocks, i-k-j inside each block.
    // C is zeroed once up front because each element accumulates across all k blocks.
    std::fill(C, C + M * N, 0.0f);
    for (int i = 0; i < M; i += tile) {
        for (int j = 0; j < N; j += tile) {
            for (int k = 0; k < K; k += tile) {
                for (int i2 = i; i2 < std::min(i + tile, M); i2++) {
                    for (int k2 = k; k2 < std::min(k + tile, K); k2++) {
                        float a = A[i2 * K + k2];
                        for (int j2 = j; j2 < std::min(j + tile, N); j2++) {
                            C[i2 * N + j2] += a * B[k2 * N + j2];
                        }
                    }
                }
            }
        }
    }
}

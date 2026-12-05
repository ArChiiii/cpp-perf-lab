
#include "matmul.hpp"
#include <algorithm>

void matmul_regblock(const float* A, const float* B, float* C, int M, int N, int K) {
    // Full 4 x 16 blocks use fixed loop bounds so c stays in registers; edge blocks use min() bounds.
    std::fill(C, C + M * N, 0.0f);

    for (int i = 0; i < M; i += 4) {
        for (int j = 0; j < N; j += 16) {
            if (M - i >= 4 && N - j >= 16) {
                float c[4][16] = {};
                for (int k = 0; k < K; k += 1) {
                    for (int l = 0; l < 4; l++) {
                        for (int m = 0; m < 16; m++) {
                            c[l][m] += A[(i + l) * K + k] * B[k * N + j + m];
                        }
                    }
                }
                for (int l = 0; l < 4; l++) {
                    for (int m = 0; m < 16; m++) {
                        C[(i + l) * N + j + m] = c[l][m];
                    }
                }
            } else {
                float c[4][16] = {};
                for (int k = 0; k < K; k += 1) {
                    for (int l = 0; l < std::min(4, M - i); l++) {
                        for (int m = 0; m < std::min(16, N - j); m++) {
                            c[l][m] += A[(i + l) * K + k] * B[k * N + j + m];
                        }
                    }
                }
                for (int l = 0; l < std::min(4, M - i); l++) {
                    for (int m = 0; m < std::min(16, N - j); m++) {
                        C[(i + l) * N + j + m] = c[l][m];
                    }
                }
            }
        }
    }
}

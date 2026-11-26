#include "matmul.hpp"

#include <thread>
#include <vector>

void matmul_threaded(const float* A, const float* B, float* C, int M, int N, int K,
                     int num_threads) {
    // Each thread owns a disjoint block of rows of C, so no two threads write the same element.
    // A and B are only read, so all threads share them. The last thread takes the leftover rows.
    std::vector<std::thread> workers;

    for (int i = 0; i < num_threads; i++) {
        workers.emplace_back([=]() {
            int start_row = i * (M / num_threads);
            int end_row = (i + 1) * (M / num_threads);
            if (i == num_threads - 1) {
                end_row = M;
            }
            matmul_naive_i_k_j(A + start_row*K, B, C + start_row*N, end_row - start_row, N, K);
        });
    }

    for (std::thread& w : workers)
        w.join();
}

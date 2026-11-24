#include "matmul.hpp"

#include <thread>
#include <vector>

void matmul_threaded(const float* A, const float* B, float* C, int M, int N, int K,
                     int num_threads) {
    // TODO(you): create num_threads std::thread objects in a std::vector, give each a range of
    // rows of C (a lambda capturing what it needs), then join() them all.
    // Each thread can reuse your fastest single-threaded kernel on its own rows.
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)num_threads;
}

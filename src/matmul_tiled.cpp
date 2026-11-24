#include "matmul.hpp"

void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K, int tile) {
    // TODO(you): loop over blocks of i, j and k, then do the small matmul inside each block.
    // Remember C must be zeroed first, and edge blocks can be smaller than tile.
    // Benchmark several tile sizes (16, 32, 64, 128) and relate the best one to the cache sizes.
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)tile;
}

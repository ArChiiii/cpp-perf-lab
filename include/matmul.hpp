#pragma once

// All matrices are dense, row-major, contiguous float arrays.
//   A is M x K, B is K x N, C is M x N.
//   Element (i, j) of A lives at A[i * K + j].
// Contract for every kernel: C = A * B. C is overwritten, not accumulated into.

// Textbook i-j-k triple loop: the baseline.
void matmul_naive(const float* A, const float* B, float* C, int M, int N, int K);

// Same arithmetic in i-k-j order, so the inner loop walks B and C at stride 1.
void matmul_naive_i_k_j(const float* A, const float* B, float* C, int M, int N, int K);

// Cache-blocked: works on tile x tile blocks so reused data stays in L1/L2.
// Correct for any M, N, K, including sizes that are not a multiple of tile.
void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K, int tile);

// Register-blocked: keeps a 4 x 16 block of C in registers for the whole k loop,
// so each loaded value of A and B is used several times and C is stored once.
void matmul_regblock(const float* A, const float* B, float* C, int M, int N, int K);

// Splits the rows of C across num_threads std::threads; each thread writes only its own rows.
void matmul_threaded(const float* A, const float* B, float* C, int M, int N, int K,
                     int num_threads);

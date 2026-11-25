#pragma once

// All matrices are dense, row-major, contiguous float arrays.
//   A is M x K, B is K x N, C is M x N.
//   Element (i, j) of A lives at A[i * K + j].
// Contract for every kernel: C = A * B. C is overwritten, not accumulated into.

// Step 1: the textbook triple loop. Get this correct first; it is your baseline.
void matmul_naive(const float* A, const float* B, float* C, int M, int N, int K);

// Step 1b: swap the loop order to i-k-j and benchmark both.
void matmul_naive_i_k_j(const float* A, const float* B, float* C, int M, int N, int K);

// Step 2: cache blocking. Work on tile x tile blocks so the data you reuse stays in L1/L2.
// Must stay correct when M, N or K is not a multiple of tile.
void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K, int tile);

// Step 3: split the work across num_threads std::threads.
// Decide what each thread owns so that no two threads write the same element of C.
void matmul_threaded(const float* A, const float* B, float* C, int M, int N, int K,
                     int num_threads);

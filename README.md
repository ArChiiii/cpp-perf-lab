# cpp-perf-lab

Single-precision matrix multiply (GEMM) in C++11, from a naive triple loop to cache-blocked, register-blocked and multithreaded versions.
Each step is checked against a double-precision reference and benchmarked in GFLOP/s.

## Build and run

```sh
cmake -S . -B build
cmake --build build
./build/test_matmul          # correctness: PASS/FAIL per kernel
./build/bench_matmul         # GFLOP/s at n = 256, 512, 1024
./build/bench_matmul 2048    # or pick sizes
```

## Correctness

Inputs are random in [-1, 1], with odd, non-square shapes (for example 127 x 129 x 130) to catch edge-of-tile bugs.
A float result passes if its error against the double reference is within 2·γ_K·Σ|a·b|, the standard worst-case rounding bound for a length-K dot product.

## Results

Machine: Apple M5, 4 performance + 6 efficiency cores, 128 KB L1d and 16 MB L2 (performance cores), 128-byte cache lines · compiler: Apple clang 21.0.0 · flags: `-O3 -std=c++11` (CMake Release).

Single-precision, n × n × n, median of 3 runs in one session (best of 3 repetitions per run).
Both tables come from the same session.

| Kernel | n | GFLOP/s | Speedup vs naive |
|---|---|---|---|
| naive (i-j-k) | 1024 | 1.92 | 1.0× |
| naive (i-k-j) | 1024 | 34.3 | 17.9× |
| tiled, tile = 32 | 1024 | 17.2 | 9.0× |
| tiled, tile = 64 | 1024 | 22.1 | 11.5× |
| tiled, tile = 128 | 1024 | 27.1 | 14.1× |
| tiled, tile = 256 | 1024 | 31.1 | 16.2× |
| register-blocked 4 × 16, 1 thread | 1024 | 96.2 | 50.1× |
| threaded (i-k-j), 10 threads | 1024 | 158.2 | 82.4× |

Thread scaling (i-k-j per thread, n = 1024):

| Threads | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| GFLOP/s | 33.3 | 66.6 | 112.9 | 120.3 | 147.4 | 158.2 |
| Speedup vs 1 thread | 1.0× | 2.0× | 3.4× | 3.6× | 4.4× | 4.7× |

## What I learned

[TODO: one or two sentences per step, in your own words: why loop order matters, which tile size won and why, how threading scaled.]

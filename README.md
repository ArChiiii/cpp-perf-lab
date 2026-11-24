# cpp-perf-lab

Single-precision matrix multiply (GEMM) in C++11, from a naive triple loop to cache-blocked and multithreaded versions.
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

Machine: [TODO: CPU, cores, L1/L2 sizes] · compiler: [TODO] · flags: `-O3` (CMake Release).

| Kernel | n | GFLOP/s | Speedup vs naive |
|---|---|---|---|
| naive (i-j-k) | 1024 | [TODO] | 1.0× |
| naive (i-k-j) | 1024 | [TODO] | |
| tiled, tile = [TODO] | 1024 | [TODO] | |
| threaded, [TODO] threads | 1024 | [TODO] | |

## What I learned

[TODO: one or two sentences per step, in your own words: why loop order matters, which tile size won and why, how threading scaled.]

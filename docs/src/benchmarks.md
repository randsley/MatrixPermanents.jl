# Benchmarks

All implementations get bit-identical inputs: seeded n×n matrices from
`benchmark/common.jl`. Each time is the minimum over repeated runs: BenchmarkTools
for calls under 1 s, otherwise the best of two. Every result is checked against
the exact permanent (integer inputs) or against MatrixPermanents (floating point,
relative tolerance 1e-6).

**Legend:** `✗` = wrong result (for example silent Int overflow); `≈` = floating-point
approximation of an exact integer permanent; `error` = threw (for example
`InexactError`); `n/a` = element type not supported; `—` = skipped because the
predicted time exceeded the 120 s budget.
Permanents.jl, thewalrus and qc-permanent are single-threaded. For integer inputs,
MatrixPermanents is called as `permanent(BigInt, A)`. `permanent(A)` would return
an `Int` and raise `OverflowError` once the exact permanent exceeds `typemax(Int)`.

## Machine

| | |
|---|---|
| CPU | Apple M1 (4 performance + 4 efficiency cores) |
| Logical cores | 8 |
| Memory (GB) | 16 |
| OS | macOS 27.2.1 |
| Julia | 1.13.3 |
| Julia threads (multi-threaded runs) | 8 |
| MatrixPermanents.jl | 0.1.0-DEV |
| Permanents.jl | 0.2.0 |
| Python | 3.12.16 |
| NumPy | 2.5.5 |
| Numba | 0.68.1 |
| thewalrus | 0.21.0 |
| qc-permanent | 0.0.1 |

## Summary

Speed-up of MatrixPermanents over the fastest *correct* other implementation, at the largest n where both produced a correct result:

| input | n | fastest other (time) | speed-up, 1 thread | speed-up, 8 threads |
|---|---:|---|---:|---:|
| Float64, randn/√n | 28 | Permanents.jl ryser (1.25 s) | 1.5× | 6.9× |
| ComplexF64, randn/√n | 28 | Permanents.jl ryser (6.35 s) | 2.7× | 13.2× |
| 0/1 integers, exact result required | 24 | qc-permanent ryser (140.7 ms) | 1.9× | 8.3× |

```@raw html
<img class="docs-light-only" src="../assets/benchmarks-light.png" alt="Benchmark times versus n, log scale, one panel per input type">
<img class="docs-dark-only" src="../assets/benchmarks-dark.png" alt="Benchmark times versus n, log scale, one panel per input type">
```

Only correct results are plotted. Each other library is shown by its fastest correct function at each n. The tables below list every measurement.

## Float64, randn/√n

| n | MatrixPermanents (8 threads) | MatrixPermanents (1 thread) | Permanents.jl ryser | Permanents.jl fast_glynn_perm | thewalrus perm (bbfg) | thewalrus perm (ryser) | qc-permanent opt | qc-permanent glynn | qc-permanent ryser |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 52 µs | 142 µs | 166 µs | 824 µs | 495 µs | 974 µs | 284 µs | 284 µs | 493 µs |
| 18 | 245 µs | 629 µs | 785 µs | 3.5 ms | 2.1 ms | 4.2 ms | 1.3 ms | 1.3 ms | 2.1 ms |
| 20 | 764 µs | 2.9 ms | 3.6 ms | 17.4 ms | 9.7 ms | 19.4 ms | 5.9 ms | 5.9 ms | 9.7 ms |
| 22 | 3.1 ms | 13.2 ms | 18.4 ms | 81.0 ms | 41.3 ms | 83.6 ms | 28.3 ms | 28.3 ms | 42.6 ms |
| 24 | 9.7 ms | 43.1 ms | 54.8 ms | 334.2 ms | 157.6 ms | 310.4 ms | 113.9 ms | 114.0 ms | 185.3 ms |
| 26 | 40.1 ms | 187.7 ms | 251.2 ms | 1.32 s | 671.5 ms | 1.33 s | 517.1 ms | 520.7 ms | 832.0 ms |
| 28 | 182.8 ms | 826.3 ms | 1.25 s | 5.58 s | 3.06 s | 6.05 s | 2.20 s | 2.20 s | 3.63 s |

## ComplexF64, randn/√n

| n | MatrixPermanents (8 threads) | MatrixPermanents (1 thread) | Permanents.jl ryser | Permanents.jl fast_glynn_perm | thewalrus perm (bbfg) | thewalrus perm (ryser) | qc-permanent opt | qc-permanent glynn | qc-permanent ryser |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 100 µs | 326 µs | 736 µs | 1.6 ms | 932 µs | 1.9 ms | 1.2 ms | 1.2 ms | 1.6 ms |
| 18 | 474 µs | 1.6 ms | 3.3 ms | 9.6 ms | 4.2 ms | 8.4 ms | 4.6 ms | 4.6 ms | 7.5 ms |
| 20 | 1.6 ms | 6.4 ms | 14.9 ms | 44.0 ms | 19.3 ms | 38.5 ms | 24.1 ms | 24.1 ms | 34.4 ms |
| 22 | 7.2 ms | 30.8 ms | 66.9 ms | 191.5 ms | 89.7 ms | 180.5 ms | 113.9 ms | 113.4 ms | 155.5 ms |
| 24 | 26.0 ms | 123.9 ms | 308.9 ms | 838.1 ms | 404.7 ms | 804.5 ms | 502.8 ms | 502.9 ms | 691.4 ms |
| 26 | 123.4 ms | 587.5 ms | 1.45 s | 3.64 s | 1.75 s | 3.59 s | 1.86 s | 1.85 s | 3.11 s |
| 28 | 483.0 ms | 2.31 s | 6.35 s | 15.78 s | 7.73 s | 15.38 s | 9.46 s | 9.41 s | 13.78 s |

## 0/1 integers, exact result required

| n | MatrixPermanents (8 threads) | MatrixPermanents (1 thread) | Permanents.jl ryser | Permanents.jl fast_glynn_perm | thewalrus perm (bbfg) | thewalrus perm (ryser) | qc-permanent opt | qc-permanent glynn | qc-permanent ryser |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 82 µs | 226 µs | error | 916 µs | 419 µs | 839 µs | 394 µs | 394 µs | 369 µs |
| 18 | 343 µs | 1.0 ms | error | 4.1 ms | 1.7 ms | 3.3 ms | 1.7 ms | 1.7 ms | 1.6 ms |
| 20 | 1.1 ms | 4.1 ms | error | 19.8 ms | 6.9 ms | 13.8 ms | 7.5 ms | 7.5 ms | 7.0 ms |
| 22 | 4.3 ms | 18.0 ms | error | 89.6 ms ✗ | 31.3 ms ✗ | 62.4 ms | 28.8 ms ✗ | 28.8 ms ✗ | 30.4 ms |
| 24 | 16.9 ms | 73.3 ms | error | 366.9 ms ✗ | 122.4 ms ✗ | 247.8 ms | 142.0 ms ✗ | 142.0 ms ✗ | 140.7 ms |
| 26 | 68.6 ms | 325.7 ms | error | 1.50 s ✗ | 542.0 ms ✗ | 1.09 s ✗ | 630.0 ms ✗ | 630.8 ms ✗ | 599.0 ms ✗ |
| 28 | 279.3 ms | 1.30 s | error | 6.04 s ✗ | 2.29 s ✗ | 4.53 s ✗ | 2.22 s ✗ | 2.22 s ✗ | 2.54 s ✗ |

## BigInt, entries in [−2⁶², 2⁶²], exact result required

| n | MatrixPermanents (8 threads) | MatrixPermanents (1 thread) | Permanents.jl ryser | Permanents.jl fast_glynn_perm | thewalrus perm (bbfg) | thewalrus perm (ryser) | qc-permanent opt | qc-permanent glynn | qc-permanent ryser |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2.8 ms | 7.7 ms | error | 89.7 ms ≈ | n/a | n/a | n/a | n/a | n/a |
| 18 | 8.9 ms | 33.7 ms | error | 407.8 ms ≈ | n/a | n/a | n/a | n/a | n/a |
| 20 | 36.9 ms | 160.9 ms | error | 2.84 s ≈ | n/a | n/a | n/a | n/a | n/a |
| 22 | 159.9 ms | 747.1 ms | error | 13.93 s ≈ | n/a | n/a | n/a | n/a | n/a |
| 24 | 744.2 ms | 3.51 s | error | 62.38 s ≈ | n/a | n/a | n/a | n/a | n/a |
| 26 | 3.35 s | 15.88 s | error | — | n/a | n/a | n/a | n/a | n/a |
| 28 | 15.88 s | 72.72 s | error | — | n/a | n/a | n/a | n/a | n/a |

## Not included

* **SUperman** (Elbek, Taşyaran, Uçar & Kaya, *Comput. Phys. Commun.* 2026,
  [github.com/SU-HPC/superman](https://github.com/SU-HPC/superman), MIT) is
  primarily a CUDA code. Its CPU mode is an OpenMP Gray-code Ryser that its
  authors describe as "very slow". It officially requires Linux and needs GCC with
  OpenMP plus GMP. It has not been built or measured on this machine.
* **Lundow & Markström** (*J. Comput. Phys.* 2022, Fortran + OpenMP/MPI): the
  download page cited in the paper (`abel.math.umu.se/~klasm/PERM/`) returns 404,
  and no public copy of the code could be found.

## Reproducing

```
benchmark/run_all.sh                       # n = 16:2:28, 120 s budget per call
BENCH_NS=16:28 BENCH_MAX_SECONDS=600 benchmark/run_all.sh
```

The script instantiates `benchmark/` (Julia: MatrixPermanents, Permanents.jl,
BenchmarkTools, CairoMakie) and `benchmark/python/` (PythonCall + CondaPkg, with
thewalrus and qc-permanent from conda-forge/PyPI). It then runs the Julia and Python
benchmarks one after the other and regenerates this page.


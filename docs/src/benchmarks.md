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
Permanents.jl, thewalrus [Gupt2019](@cite) and qc-permanent are single-threaded; SUperman (OpenMP) and
MatrixPermanents are measured on 1 thread and on all threads. For integer inputs,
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
| GPU (Metal) | Apple M1, Metal.jl 1.12.1 |
| SUperman | commit `27dfe62`, built with g++-16 (Homebrew GCC 16.2.0) 16.2.0 |

## Summary

Speed-up of MatrixPermanents over the fastest *correct* other implementation, at the largest n where both produced a correct result. The single-threaded row compares single-threaded runs only; the multi-threaded row compares against the fastest result at any thread count.

| input | MatrixPermanents | n | time | fastest other (time) | speed-up |
|---|---|---:|---:|---|---:|
| Float64, randn/√n | 1 thread | 28 | 826.3 ms | Permanents.jl ryser (1.25 s) | 1.5× |
| Float64, randn/√n | 8 threads | 28 | 182.8 ms | SUperman cpu (8 threads) (319.6 ms) | 1.7× |
| ComplexF64, randn/√n | 1 thread | 28 | 2.31 s | Permanents.jl ryser (6.35 s) | 2.7× |
| ComplexF64, randn/√n | 8 threads | 28 | 483.0 ms | SUperman cpu (8 threads) (1.50 s) | 3.1× |
| 0/1 integers, exact result required | 1 thread | 24 | 73.3 ms | qc-permanent ryser (140.7 ms) | 1.9× |
| 0/1 integers, exact result required | 8 threads | 24 | 16.9 ms | qc-permanent ryser (140.7 ms) | 8.3× |

```@raw html
<img class="docs-light-only" src="../assets/benchmarks-light.png" alt="Benchmark times versus n, log scale, one panel per input type">
<img class="docs-dark-only" src="../assets/benchmarks-dark.png" alt="Benchmark times versus n, log scale, one panel per input type">
```

Only correct results are plotted. Each other library is shown by its fastest correct function at each n. The tables below list every measurement.

## Float64, randn/√n

| n | MatrixPermanents (8 threads) | MatrixPermanents (1 thread) | Permanents.jl ryser | Permanents.jl fast_glynn_perm | thewalrus perm (bbfg) | thewalrus perm (ryser) | qc-permanent opt | qc-permanent glynn | qc-permanent ryser | SUperman cpu (8 threads) | SUperman cpu (1 thread) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 52 µs | 142 µs | 166 µs | 824 µs | 495 µs | 974 µs | 284 µs | 284 µs | 493 µs | 167 µs | 212 µs |
| 18 | 245 µs | 629 µs | 785 µs | 3.5 ms | 2.1 ms | 4.2 ms | 1.3 ms | 1.3 ms | 2.1 ms | 325 µs | 875 µs |
| 20 | 764 µs | 2.9 ms | 3.6 ms | 17.4 ms | 9.7 ms | 19.4 ms | 5.9 ms | 5.9 ms | 9.7 ms | 990 µs | 3.8 ms |
| 22 | 3.1 ms | 13.2 ms | 18.4 ms | 81.0 ms | 41.3 ms | 83.6 ms | 28.3 ms | 28.3 ms | 42.6 ms | 4.1 ms | 17.0 ms |
| 24 | 9.7 ms | 43.1 ms | 54.8 ms | 334.2 ms | 157.6 ms | 310.4 ms | 113.9 ms | 114.0 ms | 185.3 ms | 17.6 ms | 76.2 ms |
| 26 | 40.1 ms | 187.7 ms | 251.2 ms | 1.32 s | 671.5 ms | 1.33 s | 517.1 ms | 520.7 ms | 832.0 ms | 72.7 ms | 338.9 ms |
| 28 | 182.8 ms | 826.3 ms | 1.25 s | 5.58 s | 3.06 s | 6.05 s | 2.20 s | 2.20 s | 3.63 s | 319.6 ms | 1.53 s |

## ComplexF64, randn/√n

| n | MatrixPermanents (8 threads) | MatrixPermanents (1 thread) | Permanents.jl ryser | Permanents.jl fast_glynn_perm | thewalrus perm (bbfg) | thewalrus perm (ryser) | qc-permanent opt | qc-permanent glynn | qc-permanent ryser | SUperman cpu (8 threads) | SUperman cpu (1 thread) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 100 µs | 326 µs | 736 µs | 1.6 ms | 932 µs | 1.9 ms | 1.2 ms | 1.2 ms | 1.6 ms | 301 µs | 897 µs |
| 18 | 474 µs | 1.6 ms | 3.3 ms | 9.6 ms | 4.2 ms | 8.4 ms | 4.6 ms | 4.6 ms | 7.5 ms | 999 µs | 4.1 ms |
| 20 | 1.6 ms | 6.4 ms | 14.9 ms | 44.0 ms | 19.3 ms | 38.5 ms | 24.1 ms | 24.1 ms | 34.4 ms | 4.2 ms | 18.5 ms |
| 22 | 7.2 ms | 30.8 ms | 66.9 ms | 191.5 ms | 89.7 ms | 180.5 ms | 113.9 ms | 113.4 ms | 155.5 ms | 18.2 ms | 87.4 ms |
| 24 | 26.0 ms | 123.9 ms | 308.9 ms | 838.1 ms | 404.7 ms | 804.5 ms | 502.8 ms | 502.9 ms | 691.4 ms | 78.4 ms | 397.7 ms |
| 26 | 123.4 ms | 587.5 ms | 1.45 s | 3.64 s | 1.75 s | 3.59 s | 1.86 s | 1.85 s | 3.11 s | 340.7 ms | 1.78 s |
| 28 | 483.0 ms | 2.31 s | 6.35 s | 15.78 s | 7.73 s | 15.38 s | 9.46 s | 9.41 s | 13.78 s | 1.50 s | 7.71 s |

## 0/1 integers, exact result required

| n | MatrixPermanents (8 threads) | MatrixPermanents (1 thread) | MatrixPermanents (Metal GPU) | Permanents.jl ryser | Permanents.jl fast_glynn_perm | thewalrus perm (bbfg) | thewalrus perm (ryser) | qc-permanent opt | qc-permanent glynn | qc-permanent ryser | SUperman cpu (8 threads) | SUperman cpu (1 thread) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 82 µs | 226 µs | 987 µs | error | 916 µs | 419 µs | 839 µs | 394 µs | 394 µs | 369 µs | 164 µs | 216 µs |
| 18 | 343 µs | 1.0 ms | 1.3 ms | error | 4.1 ms | 1.7 ms | 3.3 ms | 1.7 ms | 1.7 ms | 1.6 ms | 312 µs | 887 µs |
| 20 | 1.1 ms | 4.1 ms | 2.5 ms | error | 19.8 ms | 6.9 ms | 13.8 ms | 7.5 ms | 7.5 ms | 7.0 ms | 992 µs | 3.8 ms |
| 22 | 4.3 ms | 18.0 ms | 4.5 ms | error | 89.6 ms ✗ | 31.3 ms ✗ | 62.4 ms | 28.8 ms ✗ | 28.8 ms ✗ | 30.4 ms | 4.0 ms ≈ | 17.3 ms ≈ |
| 24 | 16.9 ms | 73.3 ms | 23.6 ms | error | 366.9 ms ✗ | 122.4 ms ✗ | 247.8 ms | 142.0 ms ✗ | 142.0 ms ✗ | 140.7 ms | 17.8 ms ≈ | 77.5 ms ≈ |
| 26 | 68.6 ms | 325.7 ms | 98.4 ms | error | 1.50 s ✗ | 542.0 ms ✗ | 1.09 s ✗ | 630.0 ms ✗ | 630.8 ms ✗ | 599.0 ms ✗ | 72.2 ms ≈ | 344.9 ms ≈ |
| 28 | 279.3 ms | 1.30 s | 420.0 ms | error | 6.04 s ✗ | 2.29 s ✗ | 4.53 s ✗ | 2.22 s ✗ | 2.22 s ✗ | 2.54 s ✗ | 313.6 ms ≈ | 1.53 s ≈ |

## BigInt, entries in [−2⁶², 2⁶²], exact result required

| n | MatrixPermanents (8 threads) | MatrixPermanents (1 thread) | MatrixPermanents (Metal GPU) | Permanents.jl ryser | Permanents.jl fast_glynn_perm | thewalrus perm (bbfg) | thewalrus perm (ryser) | qc-permanent opt | qc-permanent glynn | qc-permanent ryser | SUperman cpu (8 threads) | SUperman cpu (1 thread) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2.8 ms | 7.7 ms | 2.6 ms | error | 89.7 ms ≈ | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 18 | 8.9 ms | 33.7 ms | 5.7 ms | error | 407.8 ms ≈ | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 20 | 36.9 ms | 160.9 ms | 18.9 ms | error | 2.84 s ≈ | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 22 | 159.9 ms | 747.1 ms | 82.4 ms | error | 13.93 s ≈ | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 24 | 744.2 ms | 3.51 s | 381.1 ms | error | 62.38 s ≈ | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 26 | 3.35 s | 15.88 s | 1.84 s | error | — | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 28 | 15.88 s | 72.72 s | 8.47 s | error | — | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

## GPU (Metal)

`permanent(A; backend = MetalBackend())` runs the multi-modular Glynn series on the
GPU through the KernelAbstractions extension (32-bit Montgomery arithmetic, one
work-item per prime and block of Gray-code indices). It is exact for integer,
Gaussian-integer and rational matrices; floating point stays on the CPU because Metal
has no `Float64`. The column "MatrixPermanents (Metal GPU)" above times it on the
same inputs; the kernel is compiled once per matrix size, in the untimed warm-up
call. On the 8-core M1 GPU it is about 1.9× faster than all eight CPU cores for wide
integers (`BigInt`, where the CPU also uses multi-modular arithmetic). For 0/1
matrices it is about 1.5× slower: there the CPU's split-word `Int128` kernel needs
no modular reduction at all, while the GPU kernel is bound by integer-multiply
throughput. The work is spread evenly over the GPU, so larger GPUs (16–40 cores)
should be correspondingly faster; that has not been measured here.

## SUperman

[SUperman](https://github.com/SU-HPC/superman) [Elbek2026](@cite),
MIT-licensed, is primarily a CUDA code. Its CPU
mode, measured here, is an OpenMP Gray-code Ryser kernel with the Nijenhuis–Wilf
half-row-sum shift (2^(n−1) terms), in `double` or `complex<double>` arithmetic; it has no exact integer mode, so `BigInt` is `n/a`
and 0/1 results are floating point. It is a command-line program that reads a
Matrix Market file, so `benchmark/superman/run_superman.jl` writes each matrix once
(17 significant digits, which round-trips `Float64`). It records the time SUperman
reports itself (`omp_get_wtime` around the computation), which excludes reading the
file and starting the process. It is built from a pinned commit by
`benchmark/superman/build.sh` (CPU only, no CUDA or MPI). SUperman officially
supports Linux; here it is built with Homebrew GCC on macOS.

## Not included

* **Lundow & Markström** [LundowMarkstrom2022](@cite), Fortran + OpenMP/MPI: the
  download page cited in the paper (`abel.math.umu.se/~klasm/PERM/`) returns 404,
  and no public copy of the code could be found.

## Reproducing

```
benchmark/run_all.sh                       # n = 16:2:28, 120 s budget per call
BENCH_NS=16:28 BENCH_MAX_SECONDS=600 benchmark/run_all.sh
```

The script instantiates `benchmark/` (Julia: MatrixPermanents, Permanents.jl,
BenchmarkTools, CairoMakie) and `benchmark/python/` (PythonCall + CondaPkg, with
thewalrus and qc-permanent from conda-forge/PyPI), and builds SUperman's CPU mode
(needs CMake and a GCC with OpenMP). It then runs the Julia, Python and SUperman
benchmarks one after the other and regenerates this page.


## References

```@bibliography
Pages = ["benchmarks.md"]
Canonical = false
```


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
Permanents.jl, thewalrus [Gupt2019](@cite), qc-permanent,
piquasso [Kolarovszki2025](@cite), SymPy and R's expperm
are single-threaded; exqalibur (the compiled core of Perceval [Heurtel2023](@cite)),
SUperman (OpenMP) and MatrixPermanents are measured on 1 thread and on all threads.
`†` marks expperm, which does extra work per term (see the R section). For integer inputs,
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
| exqalibur | 1.4.2 |
| SymPy | 1.14.0 |
| piquasso | 7.2.2 |
| R | 4.5.2 (2025-10-31) |
| expperm (CRAN) | 1.6 |
| GPU (Metal) | Apple M1, Metal.jl 1.12.1 |
| GPU (CUDA) | NVIDIA GeForce RTX 3080 Laptop GPU, CUDA.jl 5.11.3 (different machine: AMD Ryzen 9 5900HX with Radeon Graphics, Windows, Julia 1.13.4) |
| SUperman | commit `27dfe62`, built with g++-16 (Homebrew GCC 16.2.0) 16.2.0 |

## Summary

Speed-up of MatrixPermanents over the fastest *correct* other implementation, at the largest n where both produced a correct result. The single-threaded row compares single-threaded runs only; the multi-threaded row compares against the fastest result at any thread count.

| input | MatrixPermanents | n | time | fastest other (time) | speed-up |
|---|---|---:|---:|---|---:|
| Float64, randn/√n | 1 thread | 28 | 826.3 ms | Permanents.jl ryser (1.25 s) | 1.5× |
| Float64, randn/√n | 8 threads | 28 | 182.8 ms | SUperman cpu (8 threads) (319.6 ms) | 1.7× |
| ComplexF64, randn/√n | 1 thread | 28 | 2.31 s | exqalibur permanent (4.71 s) | 2.0× |
| ComplexF64, randn/√n | 8 threads | 28 | 483.0 ms | SUperman cpu (8 threads) (1.50 s) | 3.1× |
| 0/1 integers, exact result required | 1 thread | 24 | 73.3 ms | qc-permanent ryser (140.0 ms) | 1.9× |
| 0/1 integers, exact result required | 8 threads | 24 | 16.9 ms | exqalibur permanent (8 threads) (74.1 ms) | 4.4× |
| BigInt, entries in [−2⁶², 2⁶²], exact result required | 1 thread | 18 | 33.7 ms | sympy Matrix.per (39.90 s) | 1182.3× |
| BigInt, entries in [−2⁶², 2⁶²], exact result required | 8 threads | 18 | 8.9 ms | sympy Matrix.per (39.90 s) | 4480.0× |

```@raw html
<img class="docs-light-only" src="../assets/benchmarks-light.png" alt="Benchmark times versus n, log scale, one panel per input type">
<img class="docs-dark-only" src="../assets/benchmarks-dark.png" alt="Benchmark times versus n, log scale, one panel per input type">
```

Only correct results are plotted. Each other library is shown by its fastest correct function at each n; SymPy and R are in the tables only. The tables below list every measurement.

## Float64, randn/√n

| n | MatrixPermanents (8 threads) | MatrixPermanents (1 thread) | MatrixPermanents (CUDA GPU) | Permanents.jl ryser | Permanents.jl fast_glynn_perm | thewalrus perm (bbfg) | thewalrus perm (ryser) | qc-permanent opt | qc-permanent glynn | qc-permanent ryser | exqalibur (8 threads) | exqalibur (1 thread) | piquasso | SUperman cpu (8 threads) | SUperman cpu (1 thread) | SymPy Matrix.per | R expperm ryser † |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 52 µs | 142 µs | n/a | 166 µs | 824 µs | 477 µs | 962 µs | 281 µs | 284 µs | 492 µs | 341 µs | 322 µs | 2.0 ms | 167 µs | 212 µs | n/a | 1.31 s |
| 18 | 245 µs | 629 µs | n/a | 785 µs | 3.5 ms | 2.1 ms | 4.1 ms | 1.3 ms | 1.3 ms | 2.1 ms | 1.3 ms | 1.3 ms | 9.1 ms | 325 µs | 875 µs | n/a | 5.18 s |
| 20 | 764 µs | 2.9 ms | n/a | 3.6 ms | 17.4 ms | 9.7 ms | 19.4 ms | 5.9 ms | 5.9 ms | 9.7 ms | 5.2 ms | 6.0 ms | 44.0 ms | 990 µs | 3.8 ms | n/a | 20.97 s |
| 22 | 3.1 ms | 13.2 ms | n/a | 18.4 ms | 81.0 ms | 41.8 ms | 83.3 ms | 28.3 ms | 28.4 ms | 42.6 ms | 20.2 ms | 24.5 ms | 183.5 ms | 4.1 ms | 17.0 ms | n/a | 89.19 s |
| 24 | 9.7 ms | 43.1 ms | n/a | 54.8 ms | 334.2 ms | 157.2 ms | 311.1 ms | 113.8 ms | 113.8 ms | 184.9 ms | 85.9 ms | 116.9 ms | 790.7 ms | 17.6 ms | 76.2 ms | n/a | — |
| 26 | 40.1 ms | 187.7 ms | n/a | 251.2 ms | 1.32 s | 668.2 ms | 1.32 s | 517.6 ms | 514.4 ms | 831.1 ms | 432.2 ms | 483.9 ms | 3.43 s | 72.7 ms | 338.9 ms | n/a | — |
| 28 | 182.8 ms | 826.3 ms | n/a | 1.25 s | 5.58 s | 3.07 s | 6.06 s | 2.20 s | 2.21 s | 3.63 s | 2.01 s | 2.11 s | 14.67 s | 319.6 ms | 1.53 s | n/a | — |

## ComplexF64, randn/√n

| n | MatrixPermanents (8 threads) | MatrixPermanents (1 thread) | MatrixPermanents (CUDA GPU) | Permanents.jl ryser | Permanents.jl fast_glynn_perm | thewalrus perm (bbfg) | thewalrus perm (ryser) | qc-permanent opt | qc-permanent glynn | qc-permanent ryser | exqalibur (8 threads) | exqalibur (1 thread) | piquasso | SUperman cpu (8 threads) | SUperman cpu (1 thread) | SymPy Matrix.per | R expperm ryser † |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 100 µs | 326 µs | n/a | 736 µs | 1.6 ms | 941 µs | 1.9 ms | 1.2 ms | 1.2 ms | 1.6 ms | 880 µs | 513 µs | 2.2 ms | 301 µs | 897 µs | n/a | 1.54 s |
| 18 | 474 µs | 1.6 ms | n/a | 3.3 ms | 9.6 ms | 4.2 ms | 8.3 ms | 4.6 ms | 4.6 ms | 7.6 ms | 3.8 ms | 2.4 ms | 8.8 ms | 999 µs | 4.1 ms | n/a | 6.67 s |
| 20 | 1.6 ms | 6.4 ms | n/a | 14.9 ms | 44.0 ms | 19.3 ms | 38.6 ms | 24.1 ms | 24.1 ms | 34.3 ms | 16.6 ms | 11.1 ms | 41.4 ms | 4.2 ms | 18.5 ms | n/a | 28.23 s |
| 22 | 7.2 ms | 30.8 ms | n/a | 66.9 ms | 191.5 ms | 89.7 ms | 180.2 ms | 113.6 ms | 113.4 ms | 154.9 ms | 66.7 ms | 49.9 ms | 181.8 ms | 18.2 ms | 87.4 ms | n/a | — |
| 24 | 26.0 ms | 123.9 ms | n/a | 308.9 ms | 838.1 ms | 403.9 ms | 805.0 ms | 503.6 ms | 503.4 ms | 695.4 ms | 295.5 ms | 223.0 ms | 782.6 ms | 78.4 ms | 397.7 ms | n/a | — |
| 26 | 123.4 ms | 587.5 ms | n/a | 1.45 s | 3.64 s | 1.75 s | 3.60 s | 1.87 s | 1.87 s | 3.11 s | 1.45 s | 1.08 s | 3.43 s | 340.7 ms | 1.78 s | n/a | — |
| 28 | 483.0 ms | 2.31 s | n/a | 6.35 s | 15.78 s | 7.73 s | 15.38 s | 9.40 s | 9.40 s | 13.68 s | 6.44 s | 4.71 s | 14.70 s | 1.50 s | 7.71 s | n/a | — |

## 0/1 integers, exact result required

| n | MatrixPermanents (8 threads) | MatrixPermanents (1 thread) | MatrixPermanents (Metal GPU) | MatrixPermanents (CUDA GPU) | Permanents.jl ryser | Permanents.jl fast_glynn_perm | thewalrus perm (bbfg) | thewalrus perm (ryser) | qc-permanent opt | qc-permanent glynn | qc-permanent ryser | exqalibur (8 threads) | exqalibur (1 thread) | piquasso | SUperman cpu (8 threads) | SUperman cpu (1 thread) | SymPy Matrix.per | R expperm ryser † |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 82 µs | 226 µs | 987 µs | 1.6 ms | error | 916 µs | 424 µs | 845 µs | 393 µs | 400 µs | 377 µs | 308 µs | 1.1 ms | 2.1 ms | 164 µs | 216 µs | 7.85 s | 1.25 s |
| 18 | 343 µs | 1.0 ms | 1.3 ms | 1.4 ms | error | 4.1 ms | 1.7 ms | 3.3 ms | 1.7 ms | 1.7 ms | 1.6 ms | 1.1 ms | 4.7 ms | 8.8 ms | 312 µs | 887 µs | 40.99 s | 4.80 s ✗ |
| 20 | 1.1 ms | 4.1 ms | 2.5 ms | 2.6 ms | error | 19.8 ms | 7.0 ms | 13.9 ms | 7.5 ms | 7.6 ms | 7.0 ms | 4.4 ms | 20.2 ms | 41.1 ms | 992 µs | 3.8 ms | — | 18.46 s ✗ |
| 22 | 4.3 ms | 18.0 ms | 4.5 ms | 1.8 ms | error | 89.6 ms ✗ | 31.5 ms ✗ | 62.6 ms | 29.0 ms ✗ | 28.9 ms ✗ | 30.6 ms | 18.1 ms | 86.9 ms | 181.2 ms ≈ | 4.0 ms ≈ | 17.3 ms ≈ | — | 88.93 s ✗ |
| 24 | 16.9 ms | 73.3 ms | 23.6 ms | 4.9 ms | error | 366.9 ms ✗ | 123.7 ms ✗ | 248.7 ms | 142.0 ms ✗ | 142.1 ms ✗ | 140.0 ms | 74.1 ms | 369.9 ms | 783.4 ms ≈ | 17.8 ms ≈ | 77.5 ms ≈ | — | — |
| 26 | 68.6 ms | 325.7 ms | 98.4 ms | 17.2 ms | error | 1.50 s ✗ | 546.6 ms ✗ | 1.09 s ✗ | 636.2 ms ✗ | 635.1 ms ✗ | 600.7 ms ✗ | 320.3 ms ✗ | 1.59 s ✗ | 3.40 s ≈ | 72.2 ms ≈ | 344.9 ms ≈ | — | — |
| 28 | 279.3 ms | 1.30 s | 420.0 ms | 97.0 ms | error | 6.04 s ✗ | 2.31 s ✗ | 4.55 s ✗ | 2.26 s ✗ | 2.26 s ✗ | 2.56 s ✗ | 1.41 s ✗ | 6.67 s ✗ | 14.58 s ≈ | 313.6 ms ≈ | 1.53 s ≈ | — | — |

## BigInt, entries in [−2⁶², 2⁶²], exact result required

| n | MatrixPermanents (8 threads) | MatrixPermanents (1 thread) | MatrixPermanents (Metal GPU) | MatrixPermanents (CUDA GPU) | Permanents.jl ryser | Permanents.jl fast_glynn_perm | thewalrus perm (bbfg) | thewalrus perm (ryser) | qc-permanent opt | qc-permanent glynn | qc-permanent ryser | exqalibur (8 threads) | exqalibur (1 thread) | piquasso | SUperman cpu (8 threads) | SUperman cpu (1 thread) | SymPy Matrix.per | R expperm ryser † |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2.8 ms | 7.7 ms | 2.6 ms | 1.6 ms | error | 89.7 ms ≈ | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 8.04 s | n/a |
| 18 | 8.9 ms | 33.7 ms | 5.7 ms | 2.6 ms | error | 407.8 ms ≈ | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 39.90 s | n/a |
| 20 | 36.9 ms | 160.9 ms | 18.9 ms | 6.1 ms | error | 2.84 s ≈ | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | — | n/a |
| 22 | 159.9 ms | 747.1 ms | 82.4 ms | 17.4 ms | error | 13.93 s ≈ | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | — | n/a |
| 24 | 744.2 ms | 3.51 s | 381.1 ms | 98.5 ms | error | 62.38 s ≈ | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | — | n/a |
| 26 | 3.35 s | 15.88 s | 1.84 s | 524.3 ms | error | — | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | — | n/a |
| 28 | 15.88 s | 72.72 s | 8.47 s | 3.41 s | error | — | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | — | n/a |

## GPUs

`permanent(A; backend = MetalBackend())` (or `CUDABackend()`, …) runs the multi-modular Glynn series on the
GPU through the KernelAbstractions extension (32-bit Montgomery arithmetic, one
work-item per prime and block of Gray-code indices). It is exact for integer,
Gaussian-integer and rational matrices. Floating-point inputs run on GPUs that have
`Float64` (CUDA, not Metal), with a `Float64` Glynn kernel. The column "MatrixPermanents (Metal GPU)" above times it on the
same inputs; the kernel is compiled once per matrix size, in the untimed warm-up
call. On the 8-core M1 GPU it is about 1.9× faster than all eight CPU cores for wide
integers (`BigInt`, where the CPU also uses multi-modular arithmetic). For 0/1
matrices it is about 1.5× slower: there the CPU's split-word `Int128` kernel needs
no modular reduction at all, while the GPU kernel is bound by integer-multiply
throughput. The work is spread evenly over the GPU, so larger GPUs (16–40 cores)
should be correspondingly faster.

The column "MatrixPermanents (CUDA GPU)" was measured on a different machine:
NVIDIA GeForce RTX 3080 Laptop GPU (CUDA.jl 5.11.3, Windows), with the
same seeded inputs and `benchmark/cuda/run_cuda.jl`. All results are exact, and
`benchmark/cuda/check_cuda.jl` agrees with the CPU in all 14 of its cases (dense,
rectangular, rational, Gaussian-integer, block-diagonal and `:multiset`). At
n = 28 it takes 3.4 s for `BigInt` entries, against 8.5 s on the M1 GPU and 15.9 s
on the M1's eight CPU cores, and 0.10 s for 0/1 matrices, against 0.42 s and 0.28 s.
Since the CPUs differ, compare it with the other columns only as an indication.

`Float64` and `ComplexF64` on the same RTX 3080 Laptop GPU, against the 16 threads of
its own CPU (`check_cuda.jl` passes all 25 cases, floats included; relative difference
from the CPU result at most 6e-10):

| n | Float64 GPU | Float64 CPU | ComplexF64 GPU | ComplexF64 CPU |
|:--|--:|--:|--:|--:|
| 26 | 0.038 s | 0.031 s | 0.107 s | 0.076 s |
| 28 | 0.171 s | 0.105 s | 0.432 s | 0.320 s |
| 30 | 0.447 s | 0.537 s | 1.873 s | 1.408 s |

GeForce cards run `Float64` at 1/64 of their `Float32` rate, so the GPU is no faster
than the CPU here. The float path pays on data-centre GPUs (half-rate `Float64`).

## Python packages

* **thewalrus** `perm` (Numba), methods `"bbfg"` and `"ryser"`.
* **qc-permanent** (`permanent` on PyPI, C++): `opt`, `glynn` and `ryser`.
* **exqalibur** (Quandela; the C++ core of Perceval): `permanent_fl`,
  `permanent_cx` and `permanent_in`, with its default algorithm choice (Glynn on
  1–2 threads, Ryser otherwise), thread count set through
  `exqalibur.Config.compute_max_thread_count`. `permanent_in` refuses Glynn, so
  integers use `ptype = "ryser"`; it computes in `int64` and wraps silently on
  overflow, which shows as `✗` once the permanent exceeds 2⁶³. On this machine,
  8 threads (Ryser) are barely faster than 1 thread (Glynn) for real input and
  slower for complex input; only the integer path scales with threads.
* **piquasso** (`piquasso._math.permanent.permanent`, C++): BB/FG (Glynn) with
  row and column multiplicities over an n-ary Gray code
  [Morse2024](@cite). It computes in `complex128`, so real and
  0/1 inputs are passed as complex. It runs in a Python process of its own:
  once it is imported, Numba can no longer compile functions in that interpreter,
  which breaks thewalrus.
* **SymPy** `Matrix.per()`: exact, pure Python, integer inputs only.

Inputs are converted to NumPy arrays (or a SymPy `Matrix`) once, outside the timed
call. Two other Python packages were considered and left out: `permanent` 2.0.0
(PyPI) has no Apple-silicon wheel and its source build fails, and quandelibc has
been superseded by exqalibur.

## R

No CRAN package provides a matrix permanent as such. The one function found that
returns one is `ryser(A, return.permanent = TRUE)` in **expperm**
(Powell, 2019), a pure-R Gray-code Ryser loop written to compute the *expected
permutation matrix*. At every term it copies and rescales A to accumulate that
n×n matrix, so it does O(n²) work per term against O(n) for a permanent-only Ryser.
Its times (`†`) therefore overstate what a dedicated R implementation would take;
they are included because they are what an R user gets today. (The package's
Rcpp `ryser_cpp` does not return the permanent.) `benchmark/r/run_r.jl` writes
each matrix to a text file (17 significant digits) and `benchmark/r/bench.R` times
the call inside R with the same repetition policy, excluding R start-up and file
reading. It computes in `double`, so 0/1 results are approximations; from
n = 18 their relative error (2 × 10⁻¹⁰ to 5 × 10⁻⁸) fails the exactness check
(`✗`). R has no exact big-integer matrices here, so `BigInt` is `n/a`.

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

## Repeated rows

Complex Gaussian matrices whose rows take only t distinct values, the shape of
boson-sampling amplitudes with several photons in one mode. MatrixPermanents'
`:multiset` series sums over the multiplicities, ∏(μₖ + 1) terms instead of
2ⁿ⁻¹ (see [Algorithms](algorithms.md)); `:auto` should choose it on its own.
piquasso implements the same idea in Glynn form
[Morse2024](@cite) and is given the t distinct rows and their
multiplicities directly, built outside the timing; MatrixPermanents is given the
full n×n matrix, and detecting the repetitions is part of its time. Dense Glynn
and piquasso with unit multiplicities show what the structure saves. The
reference is MatrixPermanents' `:multiset` result
(`benchmark/python/run_repeated.jl`). Where piquasso is marked `✗`, it was
checked separately against a 256-bit `BigFloat` evaluation: for 8 rows × 6 at
n = 48, piquasso's relative error is 2.8 × 10², and MatrixPermanents' `Float64`
result agrees with the reference to 1 × 10⁻¹¹. The cause inside piquasso was not
investigated.

### 8 distinct rows, each repeated n/8 times

| n | MatrixPermanents `:multiset` (1 thread) | MatrixPermanents `:multiset` (8 threads) | MatrixPermanents `:auto` (8 threads) | MatrixPermanents `:glynn (dense)` (8 threads) | piquasso (multiplicities) (1 thread) | piquasso (unit multiplicities) (1 thread) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 144 µs | 144 µs | 151 µs | 101 µs | 212 µs | 2.1 ms |
| 24 | 1.5 ms | 442 µs | 455 µs | 26.1 ms | 3.4 ms | 799.1 ms |
| 32 | 10.2 ms | 2.7 ms | 2.6 ms | 9.31 s | 28.9 ms | — |
| 40 | 54.8 ms | 12.3 ms | 12.8 ms | — | 168.9 ms | — |
| 48 | 218.7 ms | 44.7 ms | 45.0 ms | — | 719.3 ms ✗ | — |
| 56 | 727.4 ms | 150.5 ms | 154.4 ms | — | 2.51 s ✗ | — |
| 64 | 2.11 s | 451.1 ms | 461.8 ms | — | 7.51 s ✗ | — |

### every row repeated twice (n/2 distinct rows)

| n | MatrixPermanents `:multiset` (1 thread) | MatrixPermanents `:multiset` (8 threads) | MatrixPermanents `:auto` (8 threads) | MatrixPermanents `:glynn (dense)` (8 threads) | piquasso (multiplicities) (1 thread) | piquasso (unit multiplicities) (1 thread) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 143 µs | 144 µs | 150 µs | 101 µs | 213 µs | 2.1 ms |
| 20 | 1.4 ms | 529 µs | 541 µs | 1.6 ms | 2.3 ms | 43.9 ms |
| 24 | 13.9 ms | 3.3 ms | 3.3 ms | 26.1 ms | 25.8 ms | 791.4 ms |
| 28 | 134.6 ms | 28.8 ms | 29.0 ms | 520.9 ms | 281.9 ms | 14.76 s |
| 32 | 1.42 s | 295.8 ms | 311.2 ms | 9.66 s | 2.88 s | — |
| 36 | 15.37 s | 3.62 s | 3.58 s | — | 31.00 s | — |
| 40 | — | 35.26 s | 34.43 s | — | — | — |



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
thewalrus, qc-permanent, exqalibur, piquasso and SymPy from conda-forge/PyPI),
installs expperm into a private R library (needs `Rscript`), and builds
SUperman's CPU mode (needs CMake and a GCC with OpenMP). It then runs the Julia,
Python, piquasso, repeated-rows, R and SUperman benchmarks one after the other
and regenerates this page.


## References

```@bibliography
Pages = ["benchmarks.md"]
Canonical = false
```


# Permanents.jl audit

- **Date:** 2026-11-29
- **Machine:** Apple M1 (8 cores), 16 GB, macOS (Darwin 27.2), Julia 1.13.3 (juliaup `release`)
- **Versions audited:**
  - The registered **v0.2.0**, installed from the General registry. It is the only registered version.
  - **main** at `ae5bdaf` (30 Oct 2024, "release v0.2.1"). The `v0.2.2` tag points at the same commit, but `Project.toml` there still says `version = "0.2.1"`.
- **Raw evidence:** `audit.jl` → `audit_output.txt`, `bench.jl` → `bench_output.txt`. Environments are in `env_registered/` and `env_main/`.

`ryser` and `fast_glynn_perm` are byte-identical between v0.2.0 and main. I checked this with a `diff` of the function bodies. Main cannot be loaded at all (see D1), so every kernel test below was run against v0.2.0, and the kernel results apply to main as well.

## Verdict on suspected defects

| # | Suspected defect | Verdict | Evidence |
|---|---|---|---|
| D1 | main fails to import (`@polyvar` without DynamicPolynomials, undefined `atol`, `polynomial_to_dict`) | **CONFIRMED** | `using Permanents` on main gives `LoadError: UndefVarError: @polyvar not defined in Permanents`. Macro expansion fails at load time, so the package cannot be used at all. In `incomplete_rank` (src/Permanents.jl:677–707), `atol` (l.682) and `polynomial_to_dict` (l.702–703) are also undefined. They would fail at runtime even if `@polyvar` were fixed. DynamicPolynomials is not in `[deps]`. `src/development.jl` does `using DynamicPolynomials` but is not included. |
| D2 | `ryser` halves row sums in place (`v ./= 2.`), so Int/BigInt input with odd row sums throws `InexactError` | **CONFIRMED** | `ryser([1 2; 3 4])` gives `InexactError: Int64(1.5)`. `ryser(BigInt.([1 2;3 4]))` gives `InexactError: BigInt(1.5)`. It fails on 7 of 8 random integer matrices for n=1..8 (section 4). `ryser(ones(Int,15,15))` throws `InexactError: Int64(7.5)`, so it fails for every all-ones J_n with odd n. |
| D3 | `ryser` returns `p*2.0`, so exact types lose exactness | **CONFIRMED** | Int input with even row sums returns `Float64` (`ryser([1 1;1 1]) == 2.0::Float64`). BigInt returns `BigFloat`. Inferred return type for `Matrix{Int}` is `Float64`. |
| D3b | Rational input | **CONFIRMED, and worse than suspected** | `ryser([1//2 1//3; 1//5 1//7])` throws `OverflowError`. `v ./= 2.` produces a `Float64` that is converted back into the `Rational{Int}` array with a huge denominator, and the product overflows. |
| D4 | `fast_glynn_perm` allocates on every Gray step | **CONFIRMED** | `U[k,:]` slices a row on every step. BenchmarkTools shows exactly 2^(n−1) + O(1) allocations: n=24 Float64 gives 16 777 272 allocs and 2.00 GiB per call; ComplexF64 gives 3.75 GiB per call. There is also a `Dict` lookup (`binary_power_dict`) on every step, and `trunc(Int, k/2)` goes through floating point. |
| D5 | `fast_glynn_perm` is type-unstable | **CONFIRMED** | `@code_warntype` shows `res::Union{Float64, Int64}` because `res = 0` is an Int literal. The final `res/num_iter` is floating-point division. |
| D6 | Square-only | **CONFIRMED** | 2×3 input: `ryser` throws `ArgumentError`, and `fast_glynn_perm` throws a bare `error("Non square matrix as input")`. |
| D7 | Single-threaded | **CONFIRMED** | The exported kernels contain no `Threads` / `@spawn`. The only threading code is commented out inside `positive_entry`. `Ryser in parallel.jl` sits at the repo root and is not part of the package. |

## Additional defects found

| # | Defect | Evidence |
|---|---|---|
| A1 | **Silent wrong answers from Int overflow (worst finding)** | `fast_glynn_perm(ones(Int,20,20))` returns `8.23e12`; the true value is 20! = 2.43e18. The Int accumulator `res` overflows. `ryser(ones(Int,22,22))` returns `1.72e19`; the true value is 22! = 1.12e21. No error and no warning in either case. |
| A2 | `fast_glynn_perm` on Int returns Float64 through `/`. On BigInt it returns `BigFloat` | The result is exact only while the BigFloat precision (256 bits by default) covers it. The return type does not match the input type. |
| A3 | 0×0 input throws | Both kernels throw `DomainError with -1` from `2^(n-1)` with n=0. By convention, per of the 0×0 matrix is 1. |
| A4 | The `ryser` docstring is wrong | It states the Ryser inclusion–exclusion formula, but the code implements the Nijenhuis–Wilf / Glynn-type halved form (2^(n−1) terms around the half-row-sums). The `fast_glynn_perm` docstring has an index typo (`∑_{j=1}^n δ_i A_{i,j}`) and says O(n·2^n) instead of O(n·2^(n−1)). |
| A5 | Version metadata is inconsistent | The `v0.2.2` tag is on a commit whose `Project.toml` says 0.2.1. Only 0.2.0 is registered. |
| A6 | Exact `Rational` works only by accident in `fast_glynn_perm` | It returns `10//1::Rational{Int}` because `0 + Rational` promotes. It still has the Int-overflow risk of A1 and no overflow checks. |

The `naive` function is correct and preserves the element type (Int → Int, BigInt → BigInt). It uses Combinatorics.jl `permutations`, and I used it as the oracle for n ≤ 8.

## Accuracy against the Fourier matrices

F_jk = exp(2πi·jk/n), unnormalised. I computed my own reference with Gray-code Glynn in 256-bit `Complex{BigFloat}`. All three claimed values are **confirmed**: the BigFloat reference gives 175747, 25219857 and 4548104883 to more than 10 significant digits.

| n | Claimed | `ryser` (ComplexF64) | Abs. err | Rel. err | `fast_glynn_perm` rel. err |
|---|---|---|---|---|---|
| 13 | 175 747 | 175746.999999999 + 4.8e-10i | 1.1e-9 | 6.3e-15 | 6.3e-15 |
| 17 | 25 219 857 | 25219856.9999990 − 2.4e-7i | 1.0e-6 | 4.1e-14 | 4.0e-14 |
| 21 | 4 548 104 883 | 4548104883.0032 + 9.3e-3i | 9.8e-3 | 2.2e-12 | 2.2e-12 |

Float64 accuracy is acceptable: the relative error grows roughly like 2^n·ε. At n=21 the imaginary part is about 1e-2, against a true value of 0. Rounding gives the correct integer up to at least n=21.

## Performance (single thread, Apple M1, Julia 1.13.3)

Inputs are random `randn(T,n,n)/√n`. Times are the BenchmarkTools minimum with `evals=1`.

| n | eltype | `ryser` | allocs | `fast_glynn_perm` | allocs / memory |
|---|---|---|---|---|---|
| 20 | Float64 | 0.004 s | 2 | 0.016 s | 1 048 624 / 112 MiB |
| 22 | Float64 | 0.018 s | 2 | 0.068 s | 4 194 356 / 480 MiB |
| 24 | Float64 | 0.055 s | 2 | 0.272 s | 16 777 272 / 2.00 GiB |
| 20 | ComplexF64 | 0.015 s | 2 | 0.042 s | 1 048 624 / 200 MiB |
| 22 | ComplexF64 | 0.066 s | 2 | 0.185 s | 4 194 356 / 864 MiB |
| 24 | ComplexF64 | 0.304 s | 2 | 0.801 s | 16 777 272 / 3.75 GiB |

For floating-point input, `ryser` is the stronger baseline. It performs 2^(n−1) steps and does not allocate. `fast_glynn_perm` is 3–5× slower, mostly because of allocation and GC. These single-thread `ryser` numbers are the baseline MatrixPermanents.jl has to beat.

## Implications for MatrixPermanents.jl

1. Exact types need a halving-free path. One option is plain Ryser with Gray code over 2^n subsets. The other is Glynn with integer δ-sums, followed by an exact division by 2^(n−1) at the end. Halving should be used only when it is exact in T, as in floats and `Rational`.
2. Overflow is the real hazard for `Int`. We need either safe accumulation (widening to `Int128` / `BigInt`, or a checked mode) or a documented, explicit policy. The baseline silently returns garbage at n=20.
3. Both kernels need a 0×0 case (return 1), rectangular support, threading, and type-stable accumulators.

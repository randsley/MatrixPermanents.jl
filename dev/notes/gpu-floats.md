# Floating-point permanents on the GPU

Status (2026-12-03): **Option A done.** Option B (double-single) is not started.

## Outcome (Option A)

* `permanent(A; backend)` accepts `Float16/32/64` and their complex types when
  `KernelAbstractions.supports_float64(backend)` is true (hook `_backend_float64`,
  fallback `true` in the core so a missing extension still gives the "load
  KernelAbstractions" error). Metal is refused with an `ArgumentError`; so is
  `method = :multiset` for floats, and `BigFloat`.
* Core: `_dense_field(sumf, A, alg, halving)` (src/pipelines.jl) holds the dense Glynn /
  Nijenhuis–Wilf / Ryser formulas and normalisation, shared by `_run_field` (CPU sum) and
  `_permanent_backend_float` (device sum, `_float_sum_backend`). `:auto` with floats is
  dense Glynn after the component split; inputs are computed in Float64/ComplexF64.
* Kernel: `_gray_float_kernel!` (ext/), one work-item per block, block sums added on the
  CPU in block order. Layout: at most 2^16 blocks, then the block length grows up to
  2^12; it depends only on nbits.
* Tests on `KernelAbstractions.CPU()` (real, complex, rectangular, Float32, 1×1, 1×4,
  components, forced layouts, a fake backend without Float64). check_cuda.jl: 25/25 on
  the RTX 3080 Laptop GPU, float cases within 6e-10 of the CPU.
* Speed, RTX 3080 Laptop GPU against its 16 CPU threads (GPU / CPU):
  Float64 n = 26, 28, 30: 0.038/0.031, 0.171/0.105, 0.447/0.537 s;
  ComplexF64: 0.107/0.076, 0.432/0.320, 1.873/1.408 s. As expected for a 1/64-rate FP64
  card: no gain. Option B is what would make GeForce (and Metal) worthwhile.

## Original plan

Status (2026-11-29): the GPU backend (`permanent(A; backend)`, package extension
`ext/MatrixPermanentsKernelAbstractionsExt.jl`) handles exact inputs only, via the
multi-modular kernel. Floats are refused because the development GPU (Apple M1, Metal)
has no `Float64`. This note describes how to add `Float64`/`ComplexF64` on a machine
whose GPU does have it. The likely target is an NVIDIA GPU under Windows with CUDA.jl.

## Before starting

* **Getting the code there.** The repository is on GitHub (public):
  `gh repo clone randsley/MatrixPermanents.jl`, then `] dev` it on Windows.
* **Which GPU.** CUDA.jl supports Windows. AMDGPU.jl (ROCm) does not support Windows,
  so an AMD card would need Linux/WSL, and is untested.
* **Check FP64 throughput first.** This decides whether the work is worth doing.
  Consumer GeForce cards run `Float64` at 1/32 (Ampere) to 1/64 (Ada) of the `Float32`
  rate. For example, an RTX 4090 has about 1.3 TFLOP/s FP64, which is the same order as
  an 8–16-core CPU. Data-centre cards (A100, H100) run FP64 at 1/2 rate, and there the
  GPU wins clearly. On a GeForce card, the faster alternative is double-single
  arithmetic (pairs of `Float32`, about 48-bit significand, roughly 10–20 FP32
  operations per FP64 operation). See "Option B" below.
  `julia> using CUDA; CUDA.versioninfo(); name(device())` shows the card.

## Option A: native Float64 kernel (simplest; good on data-centre GPUs)

1. **Guard.** In `_permanent_backend` (src/api.jl), accept `T <: Union{AbstractFloat,
   Complex{<:AbstractFloat}}` when `KernelAbstractions.supports_float64(backend)` is
   true. It is false for `MetalBackend()` and true for `CPU()`, which was checked on
   KernelAbstractions 0.10. Keep the current `ArgumentError` otherwise. The check must
   live in the extension, for example through a `_backend_float64(backend)` hook with a
   `false` fallback in the core, because the core does not depend on KernelAbstractions.
2. **Kernel.** Copy `_gray_mod_kernel!` and replace the Montgomery operations with plain
   `+ - *` on `T`. Use Glynn: `D = -2A[:, 1:n-1]`, `v0` = row sums, alternating sign,
   normalised by `ldexp(S, -(n-1))` (see `_glynn_parts` / `_run_field`). Rectangular
   matrices use the `TableWeights` table and divide by `(n-m)!`. Two independent product
   chains, as in `_lane_product`, help instruction-level parallelism. `ComplexF64` works
   unchanged: 4 multiplies per complex product.
3. **Reduction and determinism.** Each work-item produces a `T` partial sum. Copy the
   partials back per wave and add them on the CPU in block order. The layout (block
   length, wave size) depends only on `n` and the constants, never on the device, so
   results are reproducible for a given build. They will not be bitwise equal to the CPU
   path, whose blocking differs. Document that, and test with `isapprox`.
4. **Accuracy.** Gray-code Glynn in `Float64` has about 1e-12 relative error at n ≈ 28
   for random Gaussian matrices (see the CPU tests). The GPU should match that, so test
   against `permanent(big.(A))` / BigFloat for n ≤ 12 and against the CPU result
   (rtol 1e-10) for n ≈ 20–28.
5. **Tests.** Add the float cases to the "accelerator backend
   (KernelAbstractions.CPU)" testset. The CPU backend supports `Float64`, so CI covers
   the kernel logic without a GPU. Real-GPU tests stay manual, as with Metal.
0. **First run — done (2026-11-30).** RTX 3080 Laptop GPU, CUDA.jl 5.11.3, Windows,
   Julia 1.13.4: check_cuda.jl 14/14 agree with the CPU; run_cuda.jl BigInt n = 28 in
   3.4 s (M1 GPU 8.5 s), 0/1 n = 28 in 0.10 s. CUDA.jl printed "CUDA 13.5.0, but
   CUDA.jl was precompiled for CUDA 13.2.0" (driver updated after precompiling);
   harmless, cleared by re-precompiling. Original instructions: On the Windows
   machine, before any float work, check the existing exact GPU path:
   `julia --project=benchmark/cuda -e 'using Pkg; Pkg.instantiate()'`, then
   `julia --project=benchmark/cuda benchmark/cuda/check_cuda.jl` (14 cases against the
   CPU; prints PASS/FAIL) and `julia --project=benchmark/cuda benchmark/cuda/run_cuda.jl`
   (writes results/cuda.csv; the report shows a "MatrixPermanents (CUDA GPU)" column).
6. **Benchmark.** `benchmark/cuda/run_cuda.jl` exists (exact kinds): `using CUDA`,
   `backend = CUDABackend()`, and add `Float64`/`ComplexF64` to the kinds run. Add a
   "MatrixPermanents (CUDA GPU)" column in `benchmark/report.jl`. While on the Windows
   machine, also run the exact kinds there (the modular kernel should work on CUDA
   unchanged, but it has only been run on Metal).

## Option B: double-single (FP32 pairs), for GeForce cards (and Metal)

* Represent each value as `(hi, lo)::NTuple{2,Float32}` with error-free transformations:
  TwoSum for addition, and TwoProd via `fma` for multiplication (Dekker/Knuth;
  Joldes, Muller & Popescu, *ACM TOMS* 2017, "Tight and rigorous error bounds for basic
  building blocks of double-word arithmetic"). Each step needs about 20 FP32 operations
  per row, against about 2 for native FP64.
* The precision is about 2^-48 against 2^-53, and the exponent range is that of
  `Float32` (about 1e±38). Permanents overflow `Float32` range early (n! · |a|^n), so
  scale each row by a power of two, using its max-abs entry, before the kernel, and fold
  the exponents back afterwards. Glynn's row sums stay O(row norm), so this suffices.
* The same kernel would give Apple GPUs a float path too. Measure it against the CPU
  first: the M1 GPU's FP32 rate (≈ 2.6 TFLOP/s) divided by about 20 is not obviously
  faster than 8 CPU cores of FP64 NEON.

## Done when

* `permanent(randn(26, 26); backend = CUDABackend())` ≈ `permanent(randn(26, 26))` to
  1e-10, with ComplexF64 likewise, and rectangular sizes work.
* Tests pass on `CPU()` in CI; a manual CUDA run passes; the benchmark page shows the
  CUDA column; the docs (API docstring "GPUs and other accelerators", Algorithms §GPU,
  README) say which backends support floats.

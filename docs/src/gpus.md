# GPUs

`permanent` can run its exponential sum on a GPU, through
[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl). It has been
run on NVIDIA GPUs (CUDA.jl) and Apple GPUs (Metal.jl); AMD (AMDGPU.jl) and Intel
(oneAPI.jl) GPUs use the same code through KernelAbstractions but have not been tested.
This tutorial shows how to use it, what runs on the device, and when it is worth it.

The documentation is built without a GPU, so the code on this page is not run during
the build. The output shown was recorded on 2026-12-11 on a laptop with an NVIDIA
GeForce RTX 3080 Laptop GPU, Julia 1.13.5, CUDA.jl 5.11.3, and 16 CPU threads (AMD
Ryzen 9 5900HX) for the CPU comparisons. The same checks run with
`benchmark/cuda/check_cuda.jl` in the repository.

## Setup

Load the GPU package next to MatrixPermanents and pass its backend:

```julia
using MatrixPermanents, CUDA          # or Metal
be = CUDABackend()                    # or MetalBackend()

A = rand(0:1, 28, 28)
permanent(BigInt, A; backend = be) == permanent(BigInt, A)
```

```
true
```

Loading the GPU package loads KernelAbstractions, which activates the package
extension; there is nothing else to install. Without it, `backend` throws an
`ArgumentError` that says what to load.

## What runs on the device

**Exact types: identical results.** For integer, Gaussian-integer and rational
matrices the device runs the multi-modular kernel: the permanent modulo several 31-bit
primes, recombined exactly on the CPU. The result does not depend on the order of
evaluation, so it equals the CPU result exactly:

```julia
A = rand(-2^62:2^62, 26, 26)
permanent(BigInt, A; backend = be) == permanent(BigInt, A)

Q = rand(-5:5, 20, 20) .// rand(1:7, 20, 20)
permanent(Rational{BigInt}, Q; backend = be) == permanent(Rational{BigInt}, Q)
```

```
true
true
```

**Floating point: same formula, different rounding.** `Float64` and `ComplexF64`
matrices run Glynn's formula in floating point on backends that have `Float64` (CUDA
and ROCm; not Metal, whose GPUs lack it). The blocks are summed in a different
order than on the CPU, so the results differ in the last digits; on the device, as on
the CPU, they are reproducible for a given matrix size. Square matrices are balanced by
powers of two first, as on the CPU (see the floating-point tutorial).

```julia
A = randn(26, 26) ./ sqrt(26)
abs(permanent(A; backend = be) - permanent(A)) / abs(permanent(A))
```

```
6.2e-12
```

**Structure.** With `method = :auto` the matrix is first split into its blocks, as on
the CPU (the fine Dulmage–Mendelsohn blocks of a square matrix, connected components
of a rectangular one); blocks with at most 16 columns are computed on the CPU, where
a device launch would cost more than the work. Each remaining block runs dense Glynn
or, for repeated columns, the multiset series, whichever the cost model prefers.
`:frontier`, `:treewidth` and `:naive` run on the CPU only, and say so:

```julia
permanent(rand(0:1, 30, 30); backend = be, method = :treewidth)
```

```
ERROR: ArgumentError: method = :treewidth runs on the CPU only; omit `backend`
```

**Compilation.** The first call for each matrix size compiles the kernel for that
size:

```julia
A = rand(0:1, 25, 25)
@elapsed permanent(BigInt, A; backend = be)    # first call
@elapsed permanent(BigInt, A; backend = be)    # second call
```

```
0.389
0.0796
```

## When it pays

Seconds per call (second call; CPU on all 16 threads):

| Matrix | ``n`` | GPU | CPU |
|:--|:--|:--|:--|
| 0/1, exact | 24 | 0.044 | 0.013 |
| 0/1, exact | 28 | 0.095 | 0.23 |
| 0/1, exact | 30 | 0.37 | 1.0 |
| 62-bit integers, exact | 26 | 0.54 | 3.1 |
| `Float64` | 26 | 0.038 | 0.032 |
| `Float64` | 30 | 0.45 | 0.54 |
| `ComplexF64` | 26 | 0.10 | 0.094 |
| `ComplexF64` | 30 | 1.9 | 1.4 |

* **Wide exact integers** gain the most: the CPU must also run several primes (or
  `BigInt`), while the GPU runs one prime per thread. Here 5.8 times faster.
* **0/1 and small-entry matrices** gain from about ``n = 28``. Below that the CPU's
  128-bit integer kernel wins, and the launch costs dominate.
* **Floating point** on this laptop GPU runs at about the speed of 16 CPU threads:
  consumer NVIDIA GPUs compute `Float64` at 1/64 of their `Float32` rate. Data-centre
  GPUs (A100, H100) compute `Float64` at half rate and gain much more.
* **Sparse and structured matrices** stay on the CPU, where the structure-aware
  methods are far faster than any dense sum.

The Apple M1 GPU, measured separately, is about 1.9 times faster than its 8-core CPU on
wide integers and slower on 0/1 matrices (see [Benchmarks](@ref)).

## Summary

* `using CUDA` (or Metal), then `permanent(A; backend = CUDABackend())`.
* Exact types give exactly the CPU result; floating point agrees to rounding.
* Worth it for large dense exact permanents with wide entries, and for floating point
  on GPUs with fast `Float64`.
* The first call for each size compiles the kernel.

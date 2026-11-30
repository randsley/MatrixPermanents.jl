---
title: 'MatrixPermanents.jl: fast, exact and structure-aware matrix permanents in Julia'
tags:
  - Julia
  - permanent
  - combinatorics
  - boson sampling
  - exact arithmetic
  - GPU
authors:
  - name: Nigel Randsley
    orcid: 0000-0001-5291-8938
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 30 November 2026
bibliography: paper.bib
---

# Summary

The permanent of an $n \times n$ matrix $A$,
$$\operatorname{per}(A) = \sum_{\sigma \in S_n} \prod_{i=1}^{n} a_{i\sigma(i)},$$
looks like the determinant without the signs. Unlike the determinant, it is #P-hard to
compute [@Valiant1979]. It counts perfect matchings and other combinatorial structures,
and it gives the output amplitudes of linear-optical networks, which makes it the core
computation of boson-sampling simulations [@AaronsonArkhipov2013].

`MatrixPermanents.jl` is a dependency-free Julia [@Bezanson2017] package that computes
permanents of square and rectangular matrices of any `Number` type through a single
function, `permanent(A)`. It is fast for floating-point inputs and exact for exact
inputs: integer, `BigInt`, rational and Gaussian-integer matrices give the exact result,
in the input's type, or raise an `OverflowError`. They never silently return a wrong
value. The default method, `:auto`, selects an algorithm with a calibrated cost model.
That model also considers methods that exploit block structure, repeated rows or columns,
and sparsity or bandedness. An optional KernelAbstractions extension runs the exact
kernel on GPUs.

# Statement of need

Most permanent code is written for one setting, typically double-precision matrices in
photonics simulators [@Gupt2019; @Heurtel2023; @Kolarovszki2025], or a GPU cluster
[@Elbek2026]. Users with exact data, such as graph adjacency matrices, combinatorial
designs or integer test cases for physics codes, have few options. Floating-point codes
return approximations once the permanent exceeds $2^{53}$, and fixed-width integer codes
wrap around silently. In our benchmarks, every other package we measured, except SymPy,
returns a wrong or inexact 0/1 permanent somewhere between $n = 18$ and $n = 26$. SymPy
is also the only one that is exact for wide
integers, at about four orders of magnitude lower speed. A second gap is structure.
Physically relevant matrices often have repeated rows (several photons in one mode) or
small bandwidth, for which far cheaper algorithms exist. Few packages offer such
algorithms, and those that do require the user to select and prepare them.
`MatrixPermanents.jl` aims to be a default choice: it is exact when the input is exact,
competitive with the fastest dense codes, aware of structure without user effort, and
reproducible across thread counts.

# State of the field

In Python, `thewalrus` [@Gupt2019] provides Numba implementations of Ryser's formula and
of the Balasubramanian–Bax–Franklin–Glynn formula. `exqalibur`, the C++ core of Perceval
[@Heurtel2023], provides multithreaded Glynn and Ryser in double precision and `int64`.
Piquasso [@Kolarovszki2025] implements Glynn's formula with row and column multiplicities
[@Morse2024]. SymPy's `Matrix.per` is exact but written in pure Python. SUperman
[@Elbek2026] is a CUDA and OpenMP code in double precision. In Julia, `Permanents.jl`
provides single-threaded Ryser and Glynn kernels. We found no CRAN package dedicated to
the permanent. The closest, `expperm`, computes it as a by-product of an
expected-permutation-matrix calculation. The Fortran code of @LundowMarkstrom2022 is not
publicly available.

# Software design

All dense formulas (Ryser [@Ryser1963], Nijenhuis–Wilf [@NijenhuisWilf1978], and Glynn
[@Balasubramanian1980; @BaxFranklin1996; @Glynn2010], square and rectangular) are
instances of one weighted sum over the binary reflected Gray code [@Knuth2011]. They
share a single kernel that fuses the column update and the row product, with no
allocation per term. For rectangular matrices the package uses a variant of the padded
Glynn formula of @Masschelein2025 in which the padding rows collapse into a popcount
weight, so each term costs $O(m)$ rather than $O(n)$.

For exact inputs, an a priori bound on $|\operatorname{per}(A)|$ selects the accumulator.
Results that fit in 64 or 128 bits use wrapping integer arithmetic. Intermediate
overflow is harmless there, because the exact result is recovered modulo $2^{64}$ or
$2^{128}$. Wider results use multi-modular arithmetic: the series is evaluated modulo
many 31-bit primes in Montgomery form [@Montgomery1985], with the primes as contiguous
SIMD lanes, and the result is reconstructed by the Chinese remainder theorem
[@Garner1959]. The discrete-Fourier formula of @Fonollosa2026a is available as
`method = :dft`, an exact cross-check that shares no algebra with Ryser or Glynn.

Structured inputs are handled by three methods that `:auto` costs alongside the dense
ones:

- block decomposition into connected components;
- `:multiset`, a mixed-radix Gray-code series over classes of repeated rows or columns
  with $\prod_k(\mu_k+1)$ terms instead of $2^{n-1}$;
- `:frontier`, a dynamic programme over the open columns of sparse and banded matrices,
  linear in $n$ for fixed bandwidth.

Work is split into blocks whose number depends only on the problem size, and partial sums
are reduced in a fixed order. Floating-point results are therefore bitwise identical for
any thread count. The GPU extension runs the multi-modular dense and `:multiset` kernels
through KernelAbstractions, which targets Metal, CUDA and ROCm devices; it has been
tested on Apple (Metal) and NVIDIA (CUDA) GPUs.

The cost-model constants were fitted on the development machine with a calibration
script that ships with the package. The test suite has over 22,000 tests run on Julia
1.10 and 1.13. They check results against the definition, against independent formulas
and against BigFloat references, and they include allocation tests for the hot loops and
type-stability checks with JET.

# Performance

Unless stated otherwise, all timings below were taken on an Apple M1 (8 CPU threads,
8-core GPU), with identical seeded inputs given to every package. They are reported in full, together with the
scripts, on the documentation's Benchmarks page.

- **Dense floating point, $n = 28$.** `MatrixPermanents.jl` takes 0.18 s for Float64 and
  0.48 s for ComplexF64 on 8 threads. The fastest other package, SUperman's OpenMP mode,
  takes 0.32 s and 1.50 s. On one thread the times are 0.83 s and 2.31 s, against 1.25 s
  (`Permanents.jl`) and 4.71 s (`exqalibur`).
- **Exact results.** A random 0/1 matrix with $n = 28$ takes 0.28 s, and the result is
  exact. A $28 \times 28$ matrix with entries in $[-2^{62}, 2^{62}]$ takes 15.9 s on 8
  CPU threads, 8.5 s on the M1 GPU and 3.4 s on an NVIDIA RTX 3080 Laptop GPU (in a
  different machine). At $n = 18$ the same kind of input takes 8.9 ms,
  against 40 s for SymPy, the only other package exact at that width.
- **Repeated rows.** For complex matrices with 8 distinct rows, $n = 64$ takes 0.45 s.
  When every row appears twice, $n = 32$ takes 0.30 s, against 2.9 s for piquasso with
  multiplicities and 9.7 s for dense Glynn. In the 8-distinct-row case, piquasso's
  results from $n = 48$ differ from a 256-bit reference by a relative error of order
  $10^2$, while `MatrixPermanents.jl` agrees with the reference to $10^{-11}$.

# Research impact statement

The package targets three groups:

- researchers simulating linear optics and boson sampling, who need fast complex
  permanents and benefit from the repeated-row method;
- combinatorialists and graph theorists, who need exact counts;
- developers of other permanent codes, who need exact, independently checked reference
  values, including on GPUs.

The deterministic threading and the exactness policy make it suitable as a reference
implementation for testing.

# AI usage disclosure

The code, tests, documentation, benchmark scripts and a first draft of this paper were
developed with the assistance of Claude Code (Anthropic), working under the author's
direction. The author chose the scope, the algorithms and the design decisions, and is
responsible for the content. All numerical claims were checked by the test suite or
against independent reference computations, and all references were checked against
their DOIs.

# Acknowledgements

The author has no external funding to declare.

# References

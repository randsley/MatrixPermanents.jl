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
date: 11 December 2026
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
function, `permanent(A)`. It is fast for floating-point inputs, and integer, `BigInt`,
rational and Gaussian-integer inputs give the exact result in the input's type or raise
an `OverflowError`, never a silently wrong value. The default method, `:auto`, selects an algorithm with a calibrated cost model.
That model also considers methods that exploit block structure, repeated rows or columns,
and banded or tree-like sparsity, and it avoids cancellation-prone formulas where they
would lose accuracy. An optional KernelAbstractions extension runs the exact kernel on GPUs.

# Statement of need

Most permanent code is written for one setting, typically double-precision matrices in
photonics simulators [@Gupt2019; @Heurtel2023; @Kolarovszki2025], or a GPU cluster
[@Elbek2026]. Users with exact data, such as adjacency matrices or combinatorial designs,
have few options. Floating-point codes
return approximations once the permanent exceeds $2^{53}$, and fixed-width integer codes
wrap around silently. In our benchmarks, every other package we measured, except SymPy,
returns a wrong or inexact 0/1 permanent somewhere between $n = 18$ and $n = 26$. SymPy,
the only one exact for wide integers, is about four orders of magnitude slower. A second
gap is structure. Physically relevant matrices often have repeated rows (several photons
in one mode) or small bandwidth, for which far cheaper algorithms exist, but few packages
offer them without manual preparation. A third gap is floating-point accuracy. Ryser's
and Glynn's formulas are alternating sums, and for large nonnegative matrices with
repeated columns, such as those of the Bapat–Beg formula for order statistics
[@BapatBeg1989], or with columns of very different scales, they can lose every
significant digit without any warning.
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
provides single-threaded Ryser and Glynn kernels. In R, `expperm` computes the permanent as a
by-product of an expected-permutation-matrix calculation. The Fortran code of @LundowMarkstrom2022 is not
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
Results that fit in 64 or 128 bits use wrapping integer arithmetic, where intermediate
overflow is harmless. Wider results use multi-modular arithmetic: the series is evaluated modulo
many 31-bit primes in Montgomery form [@Montgomery1985], with the primes as contiguous
SIMD lanes, and the result is reconstructed by the Chinese remainder theorem
[@Garner1959]. The discrete-Fourier formula of @Fonollosa2026a is available as
`method = :dft`, an exact cross-check that shares no algebra with Ryser or Glynn.

Structured inputs are handled by five methods that `:auto` costs alongside the dense
ones:

- block decomposition into connected components;
- `:multiset`, a mixed-radix Gray-code series over classes of repeated rows or columns
  with $\prod_k(\mu_k+1)$ terms instead of $2^{n-1}$;
- `:multiset_dp`, a row-by-row expansion counting the used columns of each class
  [cf. @Barvinok1996; @Glueck2008], which adds only nonnegative terms for a nonnegative
  matrix and is chosen for nonnegative floating-point inputs with repeated columns;
- `:frontier`, a dynamic programme over the open columns of sparse and banded matrices,
  linear in $n$ for fixed bandwidth;
- `:treewidth`, a matching dynamic programme on a tree decomposition of the bipartite
  graph of nonzeros [@CifuentesParrilo2016], for sparse matrices that are tree-like but
  not banded.

Square floating-point matrices are scaled by powers of two, which is exact, so that
their rows and columns have comparable magnitudes before an alternating series is
summed. The methods that never subtract also work over semirings such as max-plus, and
`:auto` restricts itself to them for types without subtraction.
`MatrixPermanents.plan(A)` reports the method, arithmetic and estimated cost that
`permanent(A)` would use, without computing it.

Work is split into blocks whose number depends only on the problem size, and partial sums
are reduced in a fixed order. Floating-point results are therefore bitwise identical for
any thread count. The GPU extension runs the multi-modular dense and `:multiset` kernels
through KernelAbstractions, which targets Metal, CUDA and ROCm devices; it has been
tested on Apple (Metal) and NVIDIA (CUDA) GPUs.

The cost-model constants were fitted on the development machine with a calibration
script that ships with the package. The test suite has over 29,000 tests run on Julia
1.10 and 1.13. They check results against the definition, independent formulas and
BigFloat references, and include allocation and JET type-stability checks.

# Performance

Unless stated otherwise, timings were taken on an Apple M1 (8 CPU threads, 8-core GPU)
with identical seeded inputs for every package; full tables and scripts are on the
documentation's Benchmarks page.

- **Dense floating point, $n = 28$.** `MatrixPermanents.jl` takes 0.18 s for Float64 and
  0.48 s for ComplexF64 on 8 threads. The fastest other package, SUperman's OpenMP mode,
  takes 0.32 s and 1.50 s.
- **Exact results.** A random 0/1 matrix with $n = 28$ takes 0.28 s, and the result is
  exact. A $28 \times 28$ matrix with entries in $[-2^{62}, 2^{62}]$ takes 15.9 s on 8
  CPU threads, 8.5 s on the M1 GPU and 3.4 s on an NVIDIA RTX 3080 Laptop GPU. At $n = 18$ the same kind of input takes 8.9 ms,
  against 40 s for SymPy, the only other package exact at that width.
- **Repeated rows.** For complex matrices with 8 distinct rows, $n = 64$ takes 0.45 s.
  When every row appears twice, $n = 32$ takes 0.30 s, against 2.9 s for piquasso with
  multiplicities and 9.7 s for dense Glynn. With 8 distinct rows, piquasso's results
  from $n = 48$ have relative errors of order $10^2$ against a 256-bit reference;
  `MatrixPermanents.jl` agrees to $10^{-11}$.
- **Floating-point accuracy.** For the order-statistics matrices with two classes of
  $n/2$ repeated columns, the Glynn multiset series has relative errors of $10^{-10}$ at
  $n = 40$ and $10^{20}$ at $n = 200$, against a 256-bit reference. `:multiset_dp`
  stays below $2 \cdot 10^{-13}$ up to $n = 400$, in 5 ms.

# Research impact statement

The package targets researchers simulating linear optics, who need fast complex
permanents with repeated rows; combinatorialists and statisticians, who need exact counts
or accurate probabilities; and developers of other permanent codes, who need exact
reference values. Its deterministic threading and exactness policy suit it to that last
role. The documentation has five worked examples, also as Jupyter notebooks, each checked
against published, closed-form or brute-force results: photon-counting probabilities and
the Hong–Ou–Mandel effect [@HongOuMandel1987], Kekulé structures of benzenoids
[@CyvinGutman1988], domino tilings [@Kasteleyn1961; @TemperleyFisher1961], order
statistics of non-identically distributed variables [@BapatBeg1989], and identification
probabilities in disaster victim identification [@Narahara2013]. Six tutorials cover
exact arithmetic, floating-point accuracy, structure, performance and GPUs.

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

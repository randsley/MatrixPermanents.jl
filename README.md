# MatrixPermanents.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://randsley.github.io/MatrixPermanents.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://randsley.github.io/MatrixPermanents.jl/dev/)
[![Build Status](https://github.com/randsley/MatrixPermanents.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/randsley/MatrixPermanents.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Julia package](https://juliahub.com/docs/General/MatrixPermanents/stable/version.svg)](https://juliahub.com/ui/Packages/General/MatrixPermanents)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24972524.svg)](https://doi.org/10.5281/zenodo.24972524)
[![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

Fast matrix permanents in Julia, exact when the inputs are exact.

```julia
julia> using MatrixPermanents

julia> permanent([1 2; 3 4])
10

julia> permanent([1 2 3; 4 5 6])                  # rectangular (m ≤ n): injective maps
58

julia> permanent([1//2 1//3; 1//5 1//7])
29//210

julia> permanent(BigInt, ones(Int, 25, 25)) == factorial(big(25))
true

julia> permanent(randn(ComplexF64, 24, 24))         # ≈ 0.03 s on 8 threads (Apple M1)

julia> A = [i == j ? 2 : (i == 1 || j == 1 ? 1 : 0) for i in 1:1000, j in 1:1000];  # arrowhead

julia> permanent(BigInt, A) == big(2)^1000 + 999 * big(2)^998   # :auto picks :treewidth
true
```

* `permanent(A; method = :auto | :naive | :ryser | :glynn | :dft | :multiset | :multiset_dp | :frontier | :treewidth, threads = true)` for square
  and rectangular matrices of any `Number` type. Over a type without subtraction, such
  as a max-plus semiring, `:auto` uses only the methods that never subtract.
* Gray-code Ryser, Nijenhuis–Wilf and Glynn kernels, including rectangular Ryser and a
  rectangular Glynn variant with O(m) work per term. There is no allocation in the hot
  loop.
* Exact `Bool`/integer/`BigInt`/`Rational`/Gaussian-integer results, whose type follows
  the input. An a priori bound selects wrapping `Int64` or `Int128` accumulation, or,
  for wider results, multi-modular arithmetic: residues modulo many 31-bit primes,
  vectorised across primes, followed by the Chinese remainder theorem. Intermediate overflow is harmless, and an `OverflowError` is raised
  rather than returning a wrong value.
* Floating point: relative errors around 1e-12 for typical inputs. Square matrices are scaled
  by powers of two (exactly) before the alternating series, so columns of very different
  scales do not cancel, and nonnegative matrices with repeated columns use a
  cancellation-free method.
* `method = :dft`: Fonollosa's discrete-Fourier formula in modular arithmetic, an
  exact cross-check that shares no algebra with Ryser or Glynn.
* Structure-aware methods, chosen automatically by `:auto` from a calibrated cost model:
  * block decomposition: square matrices with zeros are split into their fully
    indecomposable blocks (fine Dulmage–Mendelsohn), and a zero permanent is detected
    from Hall's condition without running any kernel; rectangular ones into connected
    components;
  * `:multiset` for repeated columns or rows (Π(μ_k+1) terms instead of 2ⁿ);
  * `:frontier` for sparse and banded matrices: a row-by-row DP whose cost is
    exponential in the frontier width and linear in n for fixed bandwidth, with row
    orders (Cuthill–McKee) that recover bands hidden by row and column permutations;
  * `:treewidth` for tree-like sparsity that has no good row order: a matching DP on a
    tree decomposition of the bipartite graph of nonzeros (after Cifuentes & Parrilo,
    2016), linear in n for fixed treewidth. Examples are arrowheads (a band with a dense
    first row and column), chains of dense blocks, and random sparse matrices with a few
    nonzeros per row. It adds only products of entries, so it is exact over any
    commutative ring and free of cancellation in floating point.

  Both DPs run large layers on all threads. Choosing a method is cheap: for a
  1000 × 1000 sparse matrix `:auto` costs a few milliseconds beyond the method itself.
  `MatrixPermanents.plan(A)` shows the choice without computing the permanent: the
  method, the arithmetic, a rough time, the candidates compared and the structure found.
* GPU support through a KernelAbstractions package extension:
  `permanent(A; backend = MetalBackend())` (or `CUDABackend()`, …) runs the exact
  multi-modular kernel on the device, for integer, Gaussian-integer and rational
  matrices, including block decomposition and the `:multiset` series. On an M1 it is
  about 1.9× faster than 8 CPU threads for wide integers; an RTX 3080 Laptop GPU
  (CUDA) is about 2.5× faster again. On GPUs with `Float64` (CUDA, not Metal),
  `Float64`/`ComplexF64` matrices run there too, with dense Glynn or Ryser; on
  consumer cards, whose `Float64` rate is 1/64 of `Float32`, that is no faster than
  the CPU. Tested on Metal and CUDA; other KernelAbstractions backends (ROCm, oneAPI)
  should work but are untested.
* Deterministic multithreading: bitwise identical results for any thread count.
* No dependencies (KernelAbstractions and SparseArrays are optional weak dependencies).
* `logpermanent(A)` returns `(log|per A|, sign or phase)` with no overflow at any size,
  and `permanent_minors(A)` returns every permanental minor in one O(n² 2ⁿ) pass.
* For matrices too large for any exact method, `permanent_estimate(A)` gives a
  randomised estimate with its standard error and a guaranteed bound, reproducible
  from its seed on any number of threads: Gurvits' estimator (additive error) for any
  matrix, Mann's walk estimator (relative error) for diagonally or permutationally
  dominant ones, sequential importance sampling (unbiased, with edge marginals) for
  non-negative ones (with Sinkhorn or belief-propagation proposals), and with
  `method = :auto` exact, walk, SIS or Bethe values per block, with certified bounds
  for non-negative matrices. `MatrixPermanents.dominance(A)` gives the walk's
  dominance factor alone.
* For non-negative matrices, in polynomial time: certified bounds `permanent_bounds(A)`,
  the Bethe permanent with approximate edge marginals `bethe_permanent(A)`, and
  Sinkhorn scaling `MatrixPermanents.sinkhorn(A)`.
* Sparse input: with SparseArrays loaded, a `SparseMatrixCSC` passed to the bounds, the
  Bethe permanent, Sinkhorn scaling or `permanent_estimate` uses memory proportional
  to its nonzeros, and n × n results (beliefs, marginals) come back sparse.
* Hafnians and loop hafnians of symmetric matrices (`hafnian`, `loop_hafnian`), and
  the permanental polynomial `per(xI + A)` (`permanental_polynomial`), exactly for
  exact types.

See the [documentation](https://randsley.github.io/MatrixPermanents.jl/dev/) for the
algorithms, the exactness and overflow policy, and how `:auto` is calibrated.

## Relation to Permanents.jl

[Permanents.jl](https://github.com/benoitseron/Permanents.jl) is the earlier registered
package for matrix permanents, and the permanent backend of
[BosonSampling.jl](https://github.com/benoitseron/BosonSampling.jl). It provides
Ryser's and Glynn's formulas (`ryser`, `fast_glynn_perm`) for square floating-point
matrices, together with functions specific to boson sampling. MatrixPermanents.jl is a
separate implementation that focuses on the computation of the permanent itself:

* **Exact arithmetic.** Integer, rational and Gaussian-integer inputs give exact results
  of the same type, and overflow raises an error. In Permanents.jl v0.2.0, the
  registered version, `ryser` on integer matrices returns a `Float64` or throws an
  `InexactError`, and both functions return wrong values without warning once an `Int`
  accumulator overflows (on the all-ones matrix, `fast_glynn_perm` at n = 20 and
  `ryser` at n = 22).
* **Rectangular matrices, multithreading and GPUs**, none of which Permanents.jl supports.
* **Structure-aware methods** (`:auto`): block decomposition, repeated rows or columns,
  and sparse, banded or tree-like sparse matrices, which reach sizes far beyond the
  dense 2ⁿ methods.
* **Estimates with error bars.** Permanents.jl's `glynn_precision` stops when two
  successive estimates agree, which is not an error estimate. `permanent_estimate`
  reports the sample standard error and a bound that holds with a stated probability,
  and is reproducible from its seed.
* **Speed.** For dense `Float64` matrices, MatrixPermanents.jl on one thread is 1.5×
  faster than Permanents.jl's `ryser` at n = 28, and 7× faster on 8 threads; see the
  [benchmarks](https://randsley.github.io/MatrixPermanents.jl/dev/benchmarks/).

## Tutorials and examples

Six tutorials in the [documentation](https://randsley.github.io/MatrixPermanents.jl/dev/)
teach the package: getting started, exact arithmetic, floating point and accuracy,
structure and `:auto`, performance (threads, many small permanents, estimates), and
GPUs. The first five are also Jupyter notebooks in [`examples/notebooks`](examples/notebooks).

Worked research examples, each checked against published, closed-form or brute-force
results, are
in the [documentation](https://randsley.github.io/MatrixPermanents.jl/dev/examples/boson_sampling/)
and as Jupyter notebooks in [`examples/notebooks`](examples/notebooks):

* **Boson sampling**: photon-counting probabilities, the Hong–Ou–Mandel dip, bosons
  against distinguishable particles, and 24-photon probabilities in tens of milliseconds.
* **Kekulé structures**: perfect matchings of benzenoid hydrocarbons, checked against
  textbook counts and MacMahon's formula, up to 143×143 matrices.
* **Dimer coverings**: domino tilings of grids, checked against Kasteleyn's formula, on
  strips up to 6×200, and boards with holes.
* **Order statistics**: the Bapat–Beg formula for non-identically distributed variables,
  and why a cancellation-free method (`:multiset_dp`) is needed in floating point.
* **Disaster victim identification**: exact posterior probabilities of DNA
  identifications from rectangular permanents, with exclusions handled by block
  decomposition, and where `Float64` fails.

## Citing

If you use MatrixPermanents.jl in your work, please cite the preprint:

> N. Randsley, *MatrixPermanents.jl: fast, exact and structure-aware matrix permanents in
> Julia*, Zenodo preprint (2026),
> [doi:10.5281/zenodo.25108031](https://doi.org/10.5281/zenodo.25108031).

```bibtex
@misc{Randsley2026MatrixPermanents,
  author    = {Randsley, Nigel},
  title     = {{MatrixPermanents.jl}: fast, exact and structure-aware matrix permanents in {Julia}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25108031},
  note      = {Preprint}
}
```

To cite a specific release of the software, use its Zenodo record: version 0.2.1 is
[10.5281/zenodo.25548276](https://doi.org/10.5281/zenodo.25548276), and the concept DOI
[10.5281/zenodo.24972524](https://doi.org/10.5281/zenodo.24972524) always resolves to the
latest version.

The same information is in [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this
repository" button).

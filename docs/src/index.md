```@meta
CurrentModule = MatrixPermanents
```

# MatrixPermanents.jl

Fast matrix permanents in Julia, exact when the inputs are exact:

```math
\operatorname{per}(A) = \sum_{\sigma : [m] \hookrightarrow [n]} \prod_{i=1}^{m} a_{i,\sigma(i)} .
```

* **One main function**, [`permanent`](@ref), for square and rectangular matrices of
  any `Number` type, including semirings such as max-plus (`:auto` then uses only the
  methods that never subtract). [`logpermanent`](@ref) gives the logarithm and sign
  without overflow, and [`permanent_minors`](@ref) every permanental minor in one pass.
* **Exact arithmetic** for `Bool`, machine integers, `BigInt`, `Rational` and Gaussian
  integers. The result type follows the input. Intermediate overflow is impossible, and
  an `OverflowError` is raised if the exact result does not fit the result type.
* **Gray-code Ryser, Nijenhuis–Wilf and Glynn** kernels with O(m) work and no allocation
  per term. Results wider than 128 bits use multi-modular arithmetic: residues modulo
  many 31-bit primes, vectorised across primes, recombined by the Chinese remainder theorem.
* **Structure-aware**: fully indecomposable blocks (fine Dulmage–Mendelsohn, with
  zero permanents detected from Hall's condition), repeated rows or columns, sparse or
  banded matrices (`:frontier`) and tree-like sparsity such as arrowheads (`:treewidth`,
  a DP on a tree decomposition) are detected by `:auto` and computed far below ``2^n``
  cost (e.g. a 200×200 band matrix of bandwidth 4 in about 2 ms).
* **Accurate floating point**: relative errors around 1e-12 for typical inputs. Square
  matrices are scaled by powers of two (exactly) so that columns of different scales do
  not cancel, and nonnegative matrices with repeated columns use a cancellation-free
  method.
* **Estimates beyond exact reach**: [`permanent_estimate`](@ref) reports a standard
  error and a bound, reproducibly from a seed. It offers:
  * Gurvits' estimator for any matrix;
  * Mann's walk for dominant ones;
  * unbiased sequential importance sampling with edge marginals for non-negative ones;
  * with `method = :auto`, exact, walk, SIS or Bethe values per block, with certified
    bounds.
* **Bounds and approximations for non-negative matrices**, in polynomial time:
  [`permanent_bounds`](@ref), the Bethe permanent with approximate marginals
  ([`bethe_permanent`](@ref)) and Sinkhorn scaling.
* **Sparse input**: with SparseArrays loaded, a `SparseMatrixCSC` passed to the bounds,
  the Bethe permanent, Sinkhorn scaling or `permanent_estimate` uses memory
  proportional to its nonzeros.
* **Deterministic multithreading.** The result is bitwise identical for any thread
  count, including for floating point.
* **GPU support** (`backend = MetalBackend()`, CUDA, …) for exact integer
  permanents, through an optional KernelAbstractions extension.
* **No dependencies**, not even Julia's standard libraries (KernelAbstractions and
  SparseArrays are optional weak dependencies).

```jldoctest
julia> using MatrixPermanents

julia> permanent([1 2; 3 4])
10

julia> permanent([i == j ? 0 : 1 for i in 1:12, j in 1:12])   # derangements of 12 objects
176214841

julia> permanent([1 2 3; 4 5 6])            # rectangular: injective maps rows → columns
58

julia> permanent(big.(ones(Int, 25, 25))) == factorial(big(25))
true
```

Start Julia with several threads (`julia -t auto`) to parallelise large permanents.
`threads = false` disables threading for a single call.

## Tutorials

How to use the package, with small checked examples (also available as Jupyter
notebooks in `examples/notebooks`):

* [Getting started](@ref): what the permanent is, what `permanent` returns, rectangular
  matrices, and how large a matrix it can handle.
* [Exact arithmetic](@ref): integers of any size, rationals and Gaussian integers,
  overflow, an independent check, and your own rings and semirings.
* [Floating point and accuracy](@ref): how accurate floating-point permanents are,
  where digits can be lost, and how to check a result.
* [Structure and `:auto`](@ref "Structure and `:auto`"): blocks, repeated columns,
  bands and tree-like sparsity, what `:auto` compares, and when to choose a method.
* [Performance](@ref): timing, threads and bitwise reproducibility, many small
  permanents, and estimates of permanents too large to compute.
* [GPUs](gpus.md): running the exponential sum on a GPU, and when it pays (with output
  recorded on an NVIDIA GPU).

## Examples

Five worked examples from research applications, each checked against published or
closed-form results (also available as Jupyter notebooks in `examples/notebooks`):

* [Boson sampling](@ref "Boson sampling: photon-counting probabilities"): photon-counting probabilities in linear optics.
* [Kekulé structures](@ref "Chemistry: Kekulé structures of benzenoid hydrocarbons"): perfect matchings of benzenoid hydrocarbons.
* [Dimer coverings](@ref "Statistical physics: dimer coverings and domino tilings"): domino tilings and Kasteleyn's formula.
* [Order statistics](@ref "Statistics: order statistics of non-identical variables"): the Bapat–Beg formula, and floating-point accuracy.
* [Victim identification](@ref "Forensic genetics: disaster victim identification"): exact posterior probabilities of DNA identifications, from rectangular permanents.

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

## Contents

```@contents
Pages = ["algorithms.md", "benchmarks.md", "api.md"]
Depth = 2
```

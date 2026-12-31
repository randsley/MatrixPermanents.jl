# News

## Unreleased

### Added

* **`sample_permutations(f, A)`** calls `f(σ, logw)` for each weighted permutation that
  sequential importance sampling draws, so that any average over the permutations can be
  estimated, not only the permanent and the edge marginals. `f` is called for one sample at
  a time, in an order that does not depend on the number of threads.

### Fixed

* **Sampling with `proposal = :bp` could give estimates that were too low, without a warning.**
  This is what `method = :auto` uses. On sparse matrices close to the identity, such as
  `I + A/2`, belief propagation could settle on a single permutation and almost never draw the
  others. On one 16 × 16 matrix the log-permanent came out 0.105 too low with a reported
  standard error of 0.016, and a marginal was wrong by 0.07. The proposals now use a fractional
  exponent of 15/16 instead of 1, and a safety term of 5 % instead of 0.5 %. Sampled results
  for a given `seed` change. On some regular 0/1 matrices more samples are needed than before
  for the same accuracy, about twice as many. `:sinkhorn` is unchanged.

## v0.2.4

### Improved

* **`bethe_permanent` converges on many matrices where it used to give up.** Matrices with
  nearly separate, nearly balanced pairs could need more than the 10,000 sweeps allowed. After
  300 sweeps the iteration is now accelerated, and the result is checked before it is used. On
  2,850 synthetic matrices of 20 and 100 rows, 3 did not converge, instead of 47. Results that
  took at most 300 sweeps are the same to the last bit; others can change within the
  accuracy of the iteration (4·10⁻⁸ at most in those tests). `permanent_bounds` and `permanent_estimate`
  use the same iteration.

## v0.2.3

### Fixed

* **`bethe_permanent` could stop too early and report `converged = true`.** It stopped as
  soon as the rows and columns of the beliefs summed to 1, which does not make them a
  solution: every 2 × 2 block `[p 1-p; 1-p p]` has such sums. On matrices with nearly
  separate pairs the beliefs could be wrong: by 0.023 for
  `[1 .7 1e-6; .7 1 1e-6; 1e-6 1e-6 1]`. The iteration now also requires that a sweep no
  longer changes the beliefs, and `residual` includes that change. The bounds were valid
  before, but could be looser than necessary. Some matrices need more sweeps than before,
  and a few that were called converged no longer are. `permanent_bounds` and
  `permanent_estimate` use the same iteration, so their bounds can change slightly.
* **The certified upper bound of `bethe_permanent`** is no longer `Inf` when a belief
  rounds to 0 or 1, and entries as small as 10⁻²⁰⁰ no longer make the result `NaN`.

## v0.2.2

### Fixed

* **Permanents of badly scaled non-negative matrices.** For `Float64` (or narrower) matrices
  whose entries differ widely in size, such as `I + λA` with a large `λ` and a sparse `A`,
  cancellation could cost most of the digits of `permanent`, and all of those of
  `logpermanent`: for 8 × 8 examples the relative error of `permanent` reached 2·10⁻⁵ at
  `λ = 10⁶`, and the logarithm was wrong by 4 at `λ = 10⁹`. The existing power-of-two
  scaling stopped too early on them. They are now balanced by the powers of two nearest to
  their Sinkhorn scale factors, and the relative error stays below 10⁻¹² in the tests. The
  exact blocks of `permanent_estimate` benefit too. Well-scaled, signed and complex matrices
  give the same digits as before.

## v0.2.1

### New

* **Sparse input.** With SparseArrays loaded, a `SparseMatrixCSC` passed to
  `permanent_bounds`, `bethe_permanent`, `MatrixPermanents.sinkhorn`,
  `MatrixPermanents.dominance` or `permanent_estimate` (`:walk`, `:sis`, `:bethe`,
  `:auto`) is read through its stored entries, in memory proportional to its nonzeros.
  `beliefs`, `S` and `marginals` are then sparse. The results equal those for
  `Matrix(A)` bit for bit, except two differences:
  - the walk draws from per-row tables of nonzeros (the same estimator, different
    samples);
  - `:auto` does not compute blocks of more than 2048 rows exactly.

  The exact methods (`permanent`, `logpermanent`, `permanent_minors`, `plan`) and
  `:gurvits` still make the matrix dense. SparseArrays is a weak dependency, through
  the new extension `MatrixPermanentsSparseArraysExt`.
* **`MatrixPermanents.dominance(A)`** (public, not exported) returns `(; mu, perm,
  transposed)`: the dominance factor μ the walk estimator uses, without the cost model
  of `plan` (#4).
* **`logpermanent(A)`** returns `(log|per(A)|, sign)` for real matrices and the phase
  `per(A)/|per(A)|` for complex ones, `(-Inf, 0)` for a zero permanent. Floating-point
  matrices are split into blocks as by `permanent` and the blocks' logarithms added;
  each block has its rows scaled by powers of two so that nothing can overflow (the
  digits are those `permanent` computes), with a `BigFloat` recomputation for a block
  that would underflow. Exact types are computed exactly, then the logarithm is taken.
  `logpermanent(ones(200, 200))` is `log(200!)`, where `permanent` returns `Inf`.
* **`permanent_bounds(A)`**, **`bethe_permanent(A)`** and **`MatrixPermanents.sinkhorn(A)`**
  for non-negative real matrices, in polynomial time. `sinkhorn` scales to doubly
  stochastic (log domain, after removing the entries on no perfect matching).
  `bethe_permanent` runs belief propagation for the Bethe permanent on the nonzeros and
  returns it with its beliefs (approximate edge marginals) and a certified bracket:
  Gurvits' lower bound `log per ≥ F(β)`, and above, `F(β)` plus a concavity certificate
  for the remaining gap to `log Bethe` (valid without convergence) plus the
  `per ≤ 2^(2n/g) Bethe` factor for girth `g` (Anari–Rezaei, Dong–Jain), per block.
  `permanent_bounds` returns the best certified `(loglower, logupper)` of these and of
  the row-sum, Bregman, van der Waerden and matching bounds.
* **`permanent_minors(A)`** returns all permanental minors `D[i, j] = per(A without
  row i and column j)` of a square matrix in one pass, by differentiating Glynn's
  formula (floating point) or Ryser's (exact types: wrapping `Int64`/`Int128`, or word
  primes and Chinese remaindering), in `O(n²·2ⁿ)`, with prefix and suffix products
  instead of division. Matrices with zeros are split into their fine
  Dulmage–Mendelsohn blocks, and the minors across blocks are assembled from the
  blocks' minors and permanents. Exact results are range-checked (`OverflowError`
  naming the entry); threads do not change the result.
* **Accelerator backends** split square matrices into the fine Dulmage–Mendelsohn
  blocks under `:auto`, as the CPU does, instead of connected components only.

* **Fine Dulmage–Mendelsohn decomposition under `:auto`.** A square matrix with a
  zero entry is now split into the fully indecomposable diagonal blocks of its fine
  Dulmage–Mendelsohn decomposition (a Hopcroft–Karp perfect matching of the nonzeros,
  then the strongly connected components, by an iterative Tarjan, of the digraph it
  induces on the rows), not only into connected components. The permanent is the
  product of the blocks' permanents, each block with its own method choice, and entries
  that lie on no perfect matching drop out. For ``I + λA`` with `A` a directed network
  the cost becomes that of its largest strongly connected part (a directed acyclic
  network gives ``n`` blocks of size 1 and exactly 1). A matrix whose nonzeros contain
  no perfect matching gives exactly zero without running any kernel, also when no row
  or column is zero. Only the pattern (`iszero`) is used, so this works for every
  element type, semirings included. Explicit methods and rectangular matrices are
  unchanged.
* **`MatrixPermanents.plan`** reports this in a new `decomposition` field (whether a
  perfect matching exists, the block sizes, the number of entries on no perfect
  matching), and, for a zero permanent, names rows that violate Hall's condition.
  The plans of the blocks of a decomposition now describe what is run for them (the
  general kernels; previously small floating-point blocks were reported as using the
  small-matrix Glynn kernel, which they did not).

* **`permanent_estimate(A; method = :walk)`**: Mann's walk estimator (arXiv:2611.33485)
  for permutationally dominant matrices, real or complex: a relative error, with the
  standard error of the log-permanent, and `rtol` choosing the number of samples from
  Mann's second-moment bound (Chebyshev; Mann's Theorem 5 at `conf = 5/6`). The
  dominance factor μ is that of `A` or `transpose(A)`, whichever is larger; μ below
  `mumin = 1.25` is refused. `method = :bethe` (the Bethe approximation with its
  certified bracket), `method = :exact`, and **`method = :auto`**, which takes each fine
  Dulmage–Mendelsohn block exactly within `maxwork`, else by the walk (with the
  certified bracket for a non-negative block), else by Bethe, and combines the blocks.
* **`permanent_estimate(A; method = :sis, proposal = :bp)`**: sequential importance
  sampling with fractional belief-propagation proposals repaired along each trajectory,
  a defensive mixture that keeps it unbiased, and an exact finish on the last 12 rows
  (after Chen & Liu). It has a far larger effective sample size than the Sinkhorn
  proposals on sparse and weighted matrices (2× to 70× per second on banded, cyclic,
  3-regular and grid matrices), and `method = :auto` now uses it for sampled blocks.
* **`permanent_bounds`**: the lower bound adds the 2 × 2 block corrections of Narang &
  Perkins to the Bethe bound. These recover the factor up to 2 per nearly isolated
  2 × 2 block that the Bethe bound loses; the bound is exact for disjoint 4-cycles. It
  also tightens the brackets of `permanent_estimate`.
* **`hafnian(A)`** and **`loop_hafnian(A)`** for symmetric matrices: perfect matchings
  of general graphs, with loops weighted by the diagonal for `loop_hafnian`. They use
  the power-trace formula of Björklund, Gupt and Quesada, with traces from matrix
  powers (`O(n⁴ 2^(n/2))`). Exact types are computed exactly (`BigInt`, one exact
  division at the end), floating point in floating point, the same on any number of
  threads.
* **`permanental_polynomial(A)`**: the coefficients of `per(xI + A)` (equivalently of
  `per(I + λA)` in `λ`), exactly, by evaluating at `n + 1` integer points with
  `permanent` and interpolating.
* **`permanent_estimate(A; method = :sis)`** for non-negative matrices: Rasmussen's
  unbiased sequential importance sampling with two-sided minimum-degree ordering,
  Sinkhorn-scaled proposals repaired locally after each step, and Dulmage–Mendelsohn
  filtering when the chosen entry's scaled value is small (Elbek et al.,
  arXiv:2608.15390), per fine block. It reports the effective sample size, the
  certified bracket of `permanent_bounds`, and with `marginals = true` the
  self-normalised edge marginals. `method = :auto` uses it for non-negative blocks
  that are neither small enough to compute nor dominant (`:bethe` with
  `allow_random = false`).
* **`PermanentEstimate`**: `permanent_estimate` returns this struct instead of a named
  tuple. It has the log-scale value and phase, certified bounds, the log-scale standard
  error, the method, regime, μ, status and per-block results. The fields of the named
  tuple (`estimate`, `stderr`, `bound`, `conf`, `nsamples`, `seed`) are kept with their
  values. `MatrixPermanents.plan` reports the regime and μ.
* **`permanent_estimate(A)`**: a randomised estimate of the permanent (Gurvits'
  estimator, Glynn's formula sampled) for square matrices too large for `permanent`.
  It returns the estimate, the sample standard error, and a half-width that holds with
  probability `conf` for every matrix (Hoeffding, with a rigorous upper bound on
  ‖A‖₂). `atol` chooses the number of samples in advance to meet a bound. Results
  depend only on the matrix, `nsamples` and `seed`: the same on any number of threads
  and any Julia version (built-in xoshiro256++ generator, so the package still has no
  dependencies).

### Fixed

* `permanent_estimate(method = :walk)` reported `logstderr = 0` when every sample was
  the same (typically 0, no walk closing a cycle with few samples), which read as an
  exact value. It now reports Mann's bound ``\sqrt{E|X|^2/N}`` and the status
  `:degenerate_samples` (#7). A value with one nonzero per row stays exact.
* `permanent_estimate(method = :sis)` (and `:auto` on non-negative blocks) allocated
  about 1.2 MB per trajectory on dense blocks: the Dulmage–Mendelsohn filter, run on
  most steps there, built its graph and matching buffers afresh each time. It now
  reuses them, and a trajectory allocates nothing (#5). On a dense 40 × 40 matrix,
  10⁴ trajectories went from 11.6 GiB and 9.4 s to 10 MB and 6.9 s with `:bp`,
  and from 12.2 GiB and 5.9 s to 3 MB and 3.6 s with `:sinkhorn`.
* A sampled estimate is flagged `:below_certified_lower_bound` or
  `:above_certified_upper_bound` only when it lies outside the bracket by more than a
  few ulps. An exactly computed block on a tight bound was flagged for a rounding
  difference of 1e-17 (#6).
* `permanent(ones(ComplexF64, n, n))` was wrong from about ``n = 100`` (220 % off at
  ``n = 100``, `NaN` at ``n = 160``): `:auto` sent complex and signed real matrices with
  repeated columns to the alternating multiset series, which cancels catastrophically,
  and used the cancellation-free `:multiset_dp` only for nonnegative real ones. It now
  uses `:multiset_dp` for every floating-point matrix with repeated columns or rows
  whose states fit; it was the more accurate of the two in every case measured.
  `logpermanent` was affected the same way.

* `permanent` and `permanent_minors` lost digits on floating-point matrices whose
  columns differ in scale, despite the power-of-two equilibration: it scaled each row's
  largest entry into [1, 2), then each column's, and when one column was much larger
  than the rest, the row factors followed that column. Random 8×8 matrices with
  columns 2^±40 apart lost up to 6 digits (`permanent`) or 13 (`permanent_minors`);
  with 30 % nonzeros, half of them lost more than 8. The matrix is now balanced by a
  power-of-two Sinkhorn iteration, which removes any diagonal scaling: dense cases are
  back to about 1e-13; sparse ones much improved but not all (see the manual,
  Floating point). The CI test of `permanent_minors` on such a matrix had failed on
  Julia 1.10, whose random draws gave a harder matrix than later versions.
* Julia 1.10: runtime dispatch in `MatrixPermanents.plan` (the `structure` field was
  built as a NamedTuple of non-concrete type) and in the SIS estimator (a field read
  twice, a comprehension of tasks), and allocation tests that counted the boxing of
  test variables, failed the test suite.
* `permanent` under `:auto` multiplied the blocks of `Float16`/`Float32` matrices in the
  input type, so partial products could overflow or underflow although the permanent was
  representable: `Diagonal([1f-30, 1f-30, 1f30, 1f30])` gave 0, and the reverse order
  `Inf32`. Blocks are now multiplied in `Float64` and the product is rounded once, on the
  CPU and on accelerators, and likewise in `permanent_minors`.
* The same for `Float64` and `ComplexF64`, where there is no wider machine type:
  `Diagonal([1e-200, 1e-200, 1e200, 1e200])` gave 0, and the reverse order `Inf`. Under
  `:auto`, a product of blocks now overflows or underflows only if the permanent does (in
  `permanent_minors`, the minor). Values computed without leaving the range are unchanged.

### Changed results

* Floating-point square matrices whose columns span more than 2 bits after row scaling
  are now balanced by the power-of-two Sinkhorn iteration instead of a single sweep, so
  their values change within (much smaller) rounding. Other matrices are unchanged.
* Floating-point matrices with repeated columns or rows that are signed or complex
  now use `:multiset_dp` under `:auto` instead of the multiset series; their values
  change within (much smaller) rounding.
* Exact element types (integers, rationals, Gaussian integers, other rings): results
  are identical. Floating-point square matrices with zero entries that now split into
  more blocks, or that have no perfect matching, are computed as a product of smaller
  permanents (or as an exact zero), so their values may differ from v0.2.0 within
  rounding. Small (n ≤ 8) `Float64`/`ComplexF64` matrices that contain zeros but do not
  split keep the single-allocation Glynn kernel and their exact previous values.

### Documentation

* The Performance tutorial has a section on estimates: where `permanent_estimate`
  works (near the identity: 0.3 % at n = 60) and where an additive error cannot help
  (random Gaussian matrices).

## v0.2.0

### Fixes

* **Floating-point matrices whose columns differ greatly in scale.** Ryser's and
  Glynn's formulas, and the multiset series, sum over column subsets with rounding
  error relative to the largest terms. Square `Float64` and `ComplexF64` matrices with
  columns of very different scales could lose every digit (relative errors up to
  1e68; `[1 1e-20; 1 1e-20]` gave 0). Square floating-point matrices are now scaled by
  powers of two, exactly, before those methods. Matrices whose column scales span at
  most 2 bits are left as they are, so typical results are unchanged bit for bit.
  Rectangular matrices cannot be balanced this way; the documentation says what to
  use instead.
* **`InexactError` in the split-word `Int128` tier** for rows whose sums are close to
  2^62, for example `Rational{BigInt}` likelihood ratios with large common
  denominators. Such matrices now use the plain `Int128` kernel.
* **Types that opt in to `exact_halving`.** Rectangular Glynn divides by (n−m)!, which
  can be zero in such a type (GF(7) when n − m ≥ 7, where `:auto` chose Glynn and
  failed). They now use Ryser for rectangular matrices, and an explicit
  `method = :glynn` throws an `ArgumentError` that says why. The square Nijenhuis–Wilf
  finish computes `S + S` instead of `2S`, so it no longer needs `Int × T`.
* **`:multiset_dp` over semirings** such as max-plus counted free columns with
  `convert(T, k)`, which in max-plus adds `k` to the score. It now adds `one(T)`
  `k` times for types without their own subtraction.

### New

* **`method = :treewidth`**: a matching dynamic programme on a tree decomposition of
  the matrix's bipartite graph (after Cifuentes and Parrilo, 2016), for sparse
  matrices that are tree-like but not banded. `:auto` costs it against the other
  methods and uses it when it is cheaper.
* **`MatrixPermanents.plan(A)`** reports what `permanent` would do without computing
  it: the method, the arithmetic, the cost estimate and a rough time, the candidates
  `:auto` compared, the structure found (nonzeros, distinct rows and columns, frontier
  width, treewidth) and any block decomposition. `plan`, `PermanentPlan` and
  `exact_halving` are public (Julia 1.11 and later).
* **Semirings.** For a type that defines no `-` of its own, such as max-plus, `:auto`
  chooses among the methods that never subtract (`:naive`, `:frontier`, `:treewidth`,
  `:multiset_dp`); the methods that subtract throw an `ArgumentError` naming the
  cause.
* **Tutorials** in the documentation: Getting started, Exact arithmetic, Floating point
  and accuracy, Structure and `:auto`, Performance, and GPUs. All but GPUs (a page with
  output recorded on an NVIDIA GPU, since the documentation is built without one) are
  also notebooks in `examples/notebooks/`. The `permanent` docstring has worked examples, and
  the API page a "How do I …?" table.
* A worked example on disaster victim identification.

### Faster

* **Small dense floating-point matrices**: square `Float64` and `ComplexF64` matrices
  up to 8×8 use a single-allocation kernel (on an Apple M1, a 4×4 complex permanent
  takes 59 ns instead of 494 ns).
* **`:frontier` finds bands hidden by row and column permutations** (Cuthill–McKee
  orders): a shuffled 80×80 band of width 3 plans at 1.1e4 transitions instead of
  4.0e12.
* **`:auto` spends less time choosing**: 0.98–1.4× the time of the fastest single
  method on bands, arrowheads, grids and block chains (was 1.2–6×).

## v0.1.0

First public release.

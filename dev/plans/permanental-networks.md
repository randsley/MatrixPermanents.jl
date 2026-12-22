# MatrixPermanents.jl — work plan for PermanentalNetworks.jl support

This file lives at `dev/plans/permanental-networks.md`. In Claude Code, start in the
repository root and say, for example:

> Read `dev/plans/permanental-networks.md` and implement Phase 1. Stop when its
> acceptance checks pass and summarise what changed.

Work one phase at a time, committing straight to `main` (no feature branches);
commit and push only when asked.

---

## Context

PermanentalNetworks.jl (design revision 0.5, December 2026) computes the regularised
partition function `Zλ(A) = per(I + λA)` of a weighted directed network, its edge
marginals `pᵢⱼ = Mᵢⱼ · per(M without row i, column j) / per(M)` with `M = I + λA`,
and observables derived from them. It depends on MatrixPermanents.jl for every
numerical kernel. The exact side of MatrixPermanents.jl is already strong: Ryser,
Glynn, Nijenhuis–Wilf, multiset, frontier and treewidth methods; exact integer,
split-word, modular and DFT tiers; `plan()`; connected-component splitting; GPU
backends; and `permanent_estimate` (Gurvits' estimator).

What is missing is the approximation side and four structural pieces. Phases 1–4
below are needed for PermanentalNetworks v0.1. Phase 5 is for its v0.2. Phase 6
lists later work: do not start it unless asked.

## Ground rules (all phases)

1. **No new dependencies.** `Project.toml` has none apart from the weak
   KernelAbstractions extension; keep it that way. Write Hopcroft–Karp, Tarjan's SCC
   (iterative, no recursion), alias tables and the Bethe iteration in plain Julia.
   SparseArrays may only enter later, as a weak dependency with a package extension.
2. **Existing behaviour is preserved.** Every existing test passes unchanged. For
   exact element types, results stay identical. For floating-point types, results
   that change because a matrix now splits into more blocks may differ only within
   rounding; say so in NEWS.
3. **Determinism.** Randomised methods use the package's own xoshiro256++ streams in
   `src/estimate.jl` (`_xoshiro_stream(seed, b)`), with fixed blocks of samples per
   stream, so results depend only on the matrix, the sample count and the seed: the
   same on any number of threads and any Julia version. Add each new estimator to the
   "thread-count invariance" testset.
4. **Quality gates.** `julia --project -e 'using Pkg; Pkg.test()'` passes, including
   the JET type-stability and linting testsets and Aqua. Hot loops get an entry in
   "allocations in the hot loop".
5. **Documentation.** Every public function has a docstring with a `jldoctest`.
   Update `NEWS.md` (Unreleased), `docs/src/api.md` (including the "How do I …?"
   table), `docs/src/algorithms.md` for each new algorithm with its references, and
   `docs/src/refs.bib`.
6. **Errors.** Unsupported inputs throw an `ArgumentError` that names the cause and
   says what to use instead, in the style of the existing messages.
7. **Style.** Follow the existing code: internal functions start with `_`, constants
   live in `src/thresholds.jl`, new source files are included from
   `src/MatrixPermanents.jl` in dependency order.

---

## Phase 1 — Structural decomposition and zero detection

> **Status (2026-12-13): implemented** (src/dulmage.jl; commit 957f280). The
> differences from the specification are listed at the end of this phase.
> Since 2026-12-14, `_hopcroft_karp!` and `_tarjan_scc!` also work in a reusable
> `_MatchWork`, so the SIS filter allocates nothing per step (issue #5).

**Why.** `_components` (in `src/structured.jl`) splits only into connected
components of the bipartite graph of nonzeros. For `I + λA` of a directed network,
an edge between two strongly connected components keeps the whole matrix in one
piece, so the exact cost is that of the whole network. The fine
Dulmage–Mendelsohn decomposition factorises it, and edges that lie on no perfect
matching (marginal zero) drop out.

**Specification (square matrices; rectangular matrices keep the current path).**

1. `_perfect_matching(A)`: Hopcroft–Karp on the support (`!iszero(a_ij)`), O(m√n).
   Return the column matched to each row, or `nothing` if no perfect matching exists.
   If none exists, `per(A) = 0` exactly: return `zero(R)` without running any kernel.
2. With a perfect matching `M`, build the digraph on rows with an arc `i → i′`
   whenever `a[i, M(i′)] ≠ 0`, `i ≠ i′`. Compute its strongly connected components
   (iterative Tarjan).
3. An entry `a[i, M(i′)]` lies on some perfect matching if and only if `i` and `i′`
   are in the same strongly connected component. Entries between components can be
   set to zero without changing the permanent.
4. `per(A) = ∏ₖ per(A[Rₖ, M(Rₖ)])` over the components `Rₖ`. Feed these blocks into
   the existing per-block pipeline (`_permanent_blocks`), so each block still gets
   its own method choice.
5. Apply this in `:auto` when it yields at least two blocks. (Removed entries imply
   at least two blocks: within one strongly connected component every entry
   `a[i, M(i′)]` lies on a perfect matching.)
   Explicit methods (`method = :ryser`, etc.) keep their current behaviour.
6. Use only the structure (`iszero`), so it works for every element type, semirings
   included.
7. `plan(A)` reports the perfect-matching check, the number of fine blocks and their
   sizes, and the number of entries removed.

**Acceptance.**

- Random square matrices with planted block-triangular structure under random row
  and column permutations: blocks are found, the result equals brute force.
- A directed acyclic graph: `per(I + λA) == 1` for any `λ`, and `plan` reports `n`
  blocks of size 1.
- A matrix with a Hall violation but no zero row or column returns zero, and `plan`
  says why.
- Removed entries really are on no perfect matching (check against brute force for
  n ≤ 8).
- Exact types give identical results to the current code on the whole existing test
  suite.

**Status: done (2026-12-13).** Implemented in `src/dulmage.jl` (`_support_rows`,
`_hopcroft_karp`, `_perfect_matching`, `_tarjan_scc`, `_fine_decomposition`, with a
Hall-violation witness from alternating paths) and wired into `_permanent` and `_plan`.
Notes for later phases:

- It runs for square matrices from n = 2 with a zero entry (connected components keep
  their n ≥ 4 threshold for rectangular matrices). The small `Float64`/`ComplexF64`
  Glynn kernel (n ≤ 8) is skipped for matrices with zeros unless they do not split,
  in which case it is still used, so their values are unchanged.
- `PermanentPlan` gained the field `decomposition =
  (perfect_matching, block_sizes, removed)`, `nothing` where not computed; for a zero
  permanent, `note` names the rows that violate Hall's condition. Block plans now come
  from `_plan_block`, which follows `_dispatch` (no small Glynn kernel).
- The accelerator path (`backend = …`) splits into the same blocks since Phase 2a.
- Internal docstrings must be listed in `docs/src/internals.md`, or the docs build
  fails (`missing_docs`); Phase 1 missed this, fixed with Phase 2a.

## Phase 2 — Log-scale results and all minors

### 2a. `logpermanent`

> **Status (2026-12-13): implemented** (src/logscale.jl; commit 8f548db), with the
> accelerator path split into the same blocks. Since 2026-12-14 (0ba622d), the
> floating-point equilibration is Sinkhorn's iteration in powers of two (at most
> `EQUILIBRATE_SWEEPS` = 64), not a single sweep: one dominant column could set the
> row factors and cost digits.

**Why.** `permanent` returns the value, so per(Jₙ) overflows `Float64` from
n = 171, and PermanentalNetworks works with `log Zλ`.

**Specification.**

- `logpermanent(A; method = :auto, threads = true)` returns `(logabs, sign)` for real
  input and `(logabs, phase)` (a unit complex number) for complex input; for a zero
  permanent, `(-Inf, zero)`.
- Floating-point input: reuse the power-of-two equilibration in `src/pipelines.jl`
  (`_equilibrate`, `_scaled`) so that the scaled permanent cannot overflow, and add
  the exponent back in the log. For block decompositions, sum the logs of the
  blocks instead of multiplying values.
- Exact input: compute exactly, then take the log (BigInt where needed).
- Export `logpermanent`.

**Acceptance.** `logpermanent(ones(200, 200))` equals `sum(log, 1:200)` (log 200!) within
1e-12 relative; real and complex agreement with `log(abs(permanent(A)))` where the
latter is finite; block products agree with sums of block logs.

**Status: done (2026-12-13).** `src/logscale.jl`. Equilibration alone cannot prevent
overflow (per(Jₙ) is n! after it), so `_field_parts(A, method, threads, ranged = true)`
also scales each row by a power of two (`_range_scale`) so that its absolute sum lies
in [2^(h−1), 2^h), h ≈ `RANGE_HEADROOM_BITS` / m (600 bits in all): no term or partial
sum can overflow, and the digits are those `permanent` computes. A block whose scaled
value underflows (a permanent more than about 1670 bits below the row-sum bound, e.g.
a 3000 × 3000 tridiagonal band) is recomputed in `BigFloat`: correct, but slow (13 s
there). Exact types go through `_permanent(A, method, threads, R)` with the wide result
type. `logabs` is `Float64` for every input except `BigFloat`.

Found while testing, fixed after 2b: `permanent(ones(ComplexF64, n, n))` was wrong from
about n = 100 (220 % at n = 100, NaN at n = 160). `:auto` sent it to the alternating
multiset series, which cancels catastrophically; `:multiset_dp` (no cancellation) was
used for non-negative real floats only. `_select_field` now uses `:multiset_dp` for
every floating-point matrix (real or complex) with repeats whose states fit: its error
is relative to per(|A|), and it was 100–10000× more accurate than the series on signed
and complex matrices too.

### 2b. `permanent_minors`

> **Status (2026-12-13): implemented** (src/minors.jl; commit fd58662), with the fix
> for complex all-ones permanents found on the way. The differences from the
> specification are listed at the end of this section.

**Why.** PermanentalNetworks needs all n² permanental minors to get the marginal
matrix, from which all single-vertex and single-edge deletion scores follow.

**Specification.**

- `permanent_minors(A)` returns the n×n matrix `D` with `D[i, j] = per(A without row
  i and column j)`, square input only.
- Algorithm: differentiate Ryser's formula. With `rₖ(S) = Σ_{j∈S} a_kj`,

  `per(A) = (−1)ⁿ Σ_S (−1)^|S| ∏ₖ rₖ(S)`, so
  `D[i, j] = (−1)ⁿ Σ_{S ∋ j} (−1)^|S| ∏_{k≠i} rₖ(S)`.

  Walk the subsets in Gray-code order as the existing kernels do. For each subset,
  form all `∏_{k≠i} rₖ(S)` with prefix and suffix products (no division, so it works
  in every ring and with zero row sums), then add `±∏_{k≠i}` to `D[i, j]` for every
  `j ∈ S`. Cost O(n²·2ⁿ).
- Run it in the same arithmetic tiers as `permanent`: wrapping `Int64`/`Int128`
  (ring operations only, so wrap-around is harmless), modular with CRT, and floats
  with equilibration. Check each minor fits its result type, as `_checked_result`
  does.
- Multi-threaded over blocks of subsets, with per-task accumulators reduced in a
  fixed order (thread-count invariance).
- When Phase 1 splits `A` into blocks, use the block structure: a minor with `i`
  and `j` in the same block is that block's minor times the other blocks'
  permanents; a minor with `i` and `j` in different blocks needs the full matrix,
  which is block triangular, so compute it directly (it is often zero).

**Acceptance.** Every entry equals `permanent` of the corresponding submatrix for
random integer, rational, `Float64` and `ComplexF64` matrices up to n = 10; the
identity `Σⱼ a_ij D[i, j] = per(A)` holds for every row in exact types; thread
counts give identical results.

**Status: done (2026-12-13).** `src/minors.jl`, `permanent_minors(A; threads = true)`
and `permanent_minors(T, A)`. Differences from the specification:

- Floating point (and other `exact_halving` types) differentiates Glynn's formula,
  not Ryser's: half the terms and the accuracy of `:glynn`. The equilibration exponent
  of minor (i, j) is the permanent's less row i's and column j's. Exact types use
  Ryser's, as specified; the bound on every minor is the product of all but the
  smallest row (column) absolute sum.
- Cross-block minors are not computed "directly": with the blocks in triangular order,
  A = [B X; 0 C] gives D = [D_B·per(C), 0; D_C·Xᵀ·D_B, per(B)·D_C], so all minors
  follow from the blocks' minors and permanents in O(n³) (a 500-block bidiagonal
  matrix takes 9 ms). This runs in the same ring as the kernel (wrapping words, or each
  prime), so the exact tiers apply to the assembly too.
- A matrix with no perfect matching is not all zero: with one row missed by a maximum
  matching, D[i, j] can be nonzero when some maximum matching misses both row i and
  column j (alternating-path reach, via `_hall_witness`); those minors are computed by
  `_permanent` one by one. With two or more missed, all minors are zero.
- Blocks larger than `MAX_GRAY_BITS` (62) are refused with an `ArgumentError`.

Also fixed: the 2a `logpermanent` section of `docs/src/algorithms.md` had been inserted
inside "Structured matrices", orphaning the `:multiset`, `:frontier` and `:treewidth`
subsections; it and the new minors section now follow "Floating point".

## Phase 3 — Scaling, bounds and the Bethe permanent (non-negative real matrices)

> **Status (2026-12-13): implemented** (src/approx.jl; commit ce22efc). The
> differences from the specification are listed at the end of this phase. The lower
> bound of `permanent_bounds` was tightened in 5e (2026-12-14).

### 3a. `sinkhorn`

**Specification.**

- `sinkhorn(A; tol = 1e-12, maxiter = 10_000)` for non-negative real square `A`.
  First remove entries on no perfect matching (Phase 1), since scaling converges
  only on the total-support part. Alternate row and column normalisation, keeping
  the scale factors as logs. Return the scaled matrix `S`, `logr`, `logc`, the
  number of iterations and the final residual (largest deviation of a row or column
  sum from 1).
- Identity: `log per(A) = log per(S) − Σ logr − Σ logc`.

### 3b. `permanent_bounds`

**Specification.** `permanent_bounds(A)` returns certified `(loglower, logupper)`
for non-negative real `A`, the larger lower bound and smaller upper bound of:

- Upper: the row-sum bound on the scaled matrix, `log per(A) ≤ Σᵢ log(rowsum(S)ᵢ) −
  Σ logr − Σ logc` (valid for any scaling, converged or not); Bregman's bound
  `per(A) ≤ ∏ᵢ (rᵢ!)^(1/rᵢ)` for 0/1 matrices with row sums `rᵢ`.
- Lower: Gurvits' certificate from Schrijver's inequality, valid for **any** doubly
  stochastic `β` supported on `A`:

  `log per(A) ≥ Σ_{ij} [ β_ij log(a_ij / β_ij) + (1 − β_ij) log(1 − β_ij) ]`.

  Use the β from 3c when available, otherwise the scaled matrix `S`. Make `β`
  exactly doubly stochastic before using it (for example a final correction that
  fixes the residual), or skip the bound when the residual exceeds `tol`. State in
  the docstring that certification holds up to floating-point rounding.

### 3c. `bethe_permanent`

**Specification.**

- `bethe_permanent(A; tol = 1e-10, maxiter = 10_000, damping = 0.5)` for
  non-negative real square `A`. After Phase 1 pruning and Sinkhorn balancing, run
  the standard belief-propagation fixed point for the permanent in the log domain:

  `a_ij = 1 / Σ_{k≠j} B_ik b_ik`, `b_ij = 1 / Σ_{ℓ≠i} B_ℓj a_ℓj`,
  `β_ij = B_ij a_ij b_ij / (1 + B_ij a_ij b_ij)`,

  with damping in the log domain, iterating only over nonzeros (O(nnz) per sweep).
- Return a struct with: the Bethe log-permanent `log Bethe(A) = max_β F(β)` with
  `F` the expression in 3b; the beliefs `β` (approximate marginals, doubly
  stochastic); the number of iterations; the residual; a convergence flag.
- Bracket: `log Bethe(A) ≤ log per(A) ≤ log Bethe(A) + (n/2) log 2`
  (Gurvits 2011; Anari & Rezaei, SIAM J. Comput. 54(4), 2025). If the bipartite
  support graph has girth at least an even `g ≥ 4`, the upper factor tightens to
  `(2n/g) log 2` (Dong & Jain, arXiv:2609.02017): compute the girth (BFS) and use the
  smaller factor. The upper bound needs the maximiser: report it as certified only
  when the iteration converged; otherwise report the lower bound alone. A fixed
  point reached to `tol` is only approximately the maximiser, so `F(β)` can fall
  slightly short of `log Bethe(A)`: state in the docstring that the upper bound is
  certified up to the convergence tolerance as well as floating-point rounding.

**Acceptance for Phase 3.** On random non-negative matrices with n ≤ 20 (dense,
sparse, banded, block-structured, reciprocity-heavy `I + λA`): the bracket always
contains the exact value; the Sinkhorn identity holds to 1e-10; beliefs are doubly
stochastic to `tol`; for a disjoint union of 4-cycles the Bethe upper factor is
attained (tightness test); results are identical across thread counts.

**Status: done (2026-12-13).** `src/approx.jl`: `permanent_bounds` and `bethe_permanent`
(exported), `MatrixPermanents.sinkhorn` and `BethePermanent` (public, not exported:
`sinkhorn` is a common name). References checked: Gurvits' Theorem 2.2 and Dong & Jain's
Theorem 1.3 against the arXiv text, the rest with Scite; Bregman (1973) has no DOI
record, so Bregman's theorem is cited through Schrijver's 1978 proof. Differences from
the specification:

- The Bethe upper bound does not rely on convergence: `F` is concave on the doubly
  stochastic matrices supported on A, so with potentials λ, μ such that λᵢ + μⱼ ≥
  ∂F/∂βᵢⱼ on the support, log Bethe − F(β) ≤ Σ βᵢⱼ(λᵢ + μⱼ − ∂F/∂βᵢⱼ). μ comes from the
  messages (exact at a fixed point) and λᵢ = maxⱼ(∂F/∂βᵢⱼ − μⱼ); the smaller of this and
  its transpose is `gap`. It is infinite (no upper bound) only if a belief rounds to
  exactly 0 or 1.
- The girth factor is applied per fully indecomposable block with that block's girth.
- Beliefs are made doubly stochastic by a final Sinkhorn pass on β (keeping the best
  iterate); the lower bound is reported only if the result is within `tol`.
- 2 × 2 blocks and single cycles have zero Bethe entropy: F is linear there and the
  maximiser is on the boundary, so BP drifts towards it; the bounds stay valid.
- `permanent_bounds` also uses the product along a perfect matching (exact for
  triangular patterns, which return `(L, L)`), van der Waerden per block, and the
  row-sum and Bregman bounds with and without the Sinkhorn scaling.
- No `threads` keyword: everything is sequential and deterministic.

## Phase 4 — Mann's walk estimator, a result type and `:auto` for estimates

> **Status (2026-12-13): implemented** (src/walk.jl, src/estimators.jl). Departures:
> `permanent_estimate` keeps `method = :gurvits` as its default, so existing calls and
> pinned values are unchanged; `:auto` is opt-in. `nsamples`/`rtol` choose N by
> Chebyshev at `conf` (default 0.99) instead of the median of means. A `:bethe` value
> below another certified lower bound (van der Waerden's, on dense matrices) is raised
> to it. The `PermanentEstimate` compatibility values are stored fields, not
> `getproperty` properties. `:exact`, `:bethe` and `:auto` are called through an
> inference barrier, so that a first call of the samplers does not compile the exact
> pipelines; JET's optimisation checks therefore target the kernels. Run times as
> μ → 1 are in dev/notes/walk-estimator.md.
>
> Later (2026-12-14, cad31f1):
> - **`MatrixPermanents.dominance(A) -> (; mu, perm, transposed)`** is public (issue
>   #4). PermanentalNetworks.jl's `regime` should call it instead of the internal
>   `_best_dominance`.
> - **Degenerate samples (issue #7).** When every walk sample is the same (usually
>   0, because no walk closed a cycle), `logstderr` is Mann's bound √(E|X|²/N) and
>   `status` is `:degenerate_samples`, instead of a zero standard error. A matrix
>   with one nonzero per row stays exact.

### 4a. Walk estimator

**Source.** R. L. Mann, *Fast algorithms for permanents of permutationally-dominant
matrices*, arXiv:2611.33485 (2026). Read the paper before implementing; the
specification below summarises it.

**Specification.** `permanent_estimate(A; method = :walk, rtol, nsamples, seed)` for
real or complex square `A`.

1. Find `π(u) = argmax_v |a_uv|` for each row. If `π` is not a permutation, the
   matrix is not permutationally dominant for any μ > 1: throw an `ArgumentError`
   that suggests `method = :bethe` or `:auto`.
2. `ρ_u = Σ_{x≠u} |a_{u,π(x)}| / |a_{u,π(u)}|` and `μ = 1 / max_u ρ_u`. Also compute
   μ for `transpose(A)` and use whichever is larger. Refuse if `μ ≤ μ_min`
   (constant `WALK_MU_MIN = 1.25` in `thresholds.jl`; overridable by keyword).
   For `I + λA` with zero diagonal and non-negative `A` (and `λ · max row sum < 1`),
   `π` is the identity, `μ(A) = 1 / (λ · max row sum)` and
   `μ(transpose(A)) = 1 / (λ · max column sum)`, so the μ used is
   `1 / (λ · r(A))` with `r(A) = min(max row sum, max column sum)`, matching
   PermanentalNetworks.jl's regime rule.
3. Cycle weights: `w_γ = ∏_{u∈γ} a_{u,π(γ(u))} / a_{u,π(u)}`.
4. One sample (the paper's walk estimator): choose `u` uniformly; `ρ = (u)`,
   `Γ = ()`, `v = u`, `X = 0`. Repeat: from `v`, move to `x ≠ v` with probability
   `|a_{v,π(x)}| / |a_{v,π(v)}|`, or stop and return `X` with the remaining
   probability `1 − ρ_v`. After a move: if `v == u`, append the cycle `ρ` to `Γ`,
   reset `ρ = (u)` and add
   `(−1)^(|Γ|−1) · n / (|Γ| · |γ|) · ∏_{γ′∈Γ} w_γ′ / |w_γ′|` to `X`, where `γ` is
   the cycle just closed; else if `v` is already in `ρ`, append the cycle from `v`
   to the end of `ρ` to `Γ` and truncate `ρ` after `v`; else append `v` to `ρ`.
   Use one alias table per row (O(n²) preprocessing) so each step is O(1).
5. `E[X] = log Z_P` and `log per(A) = Σ_u log a_{u,π(u)} + log Z_P`. Estimate by the
   mean of `N` samples. With `rtol = ε`, use
   `N = ⌈6 n² ε⁻² (μ² + 1)/(μ² − 1)²⌉` (relative error ε with probability ≥ 5/6, per
   the paper); for higher confidence, take the median of independent means.
   *Checked against the paper (arXiv:2611.33485v1, Lemma 4 and Theorem 5):* the two
   constants agree. Theorem 5 applies Chebyshev at deviation `ε/2`, not `ε`, so
   `4E|X|²/(Nε²) ≤ 1/6` needs exactly `N = 6n²ε⁻²(μ²+1)/(μ²−1)²`; deviation `ε/2` in
   the log gives relative error `e^{ε/2} − 1 ≤ ε`. (The earlier draft's 1.5 assumed
   deviation `ε`.) The implementation uses the same step at confidence `conf`,
   `N = ⌈4E|X|²/((1 − conf) ε²)⌉`, which is Theorem 5 at `conf = 5/6`.
   Report the standard error of the mean of `X`, which is the standard error of
   the log-permanent.
6. Determinism as in ground rule 3: fixed sample blocks per xoshiro stream.

**Acceptance.** For `I + λA` and random diagonally dominant real and complex
matrices with n ≤ 25 over μ ∈ {1.1, 1.25, 1.5, 2, 4} (μ = 1.1 is below
`WALK_MU_MIN`, so pass the override keyword; also test that the default refuses
it): the exact log-permanent lies
within 4 standard errors in at least 99% of 500 seeded runs; the mean of X over many
seeds is unbiased within its standard error; the empirical second moment of `X` is
at most `n²(μ² + 1)/(4(μ² − 1)²)`; record the run time as μ → 1 in the benchmark notes
to confirm the default floor.

### 4b. `PermanentEstimate`

Replace the named tuple returned by `permanent_estimate` with a public struct:

| field | meaning |
|---|---|
| `method` | `:gurvits`, `:walk`, `:bethe`, `:exact` (later `:sis`) |
| `regime` | `:exact`, `:dominant` or `:general` |
| `mu` | dominance factor (`NaN` when not computed) |
| `logvalue` | estimate of `log|per(A)|` |
| `phase` | sign or unit complex phase of the estimate (`1` when unknown) |
| `loglower`, `logupper` | certified bounds, `-Inf`/`Inf` when none |
| `logstderr` | standard error on the log scale, `NaN` for deterministic results |
| `nsamples`, `seed` | sampling provenance, `0` and `nothing` when deterministic |
| `status` | `:ok`, `:not_converged`, `:below_certified_lower_bound`, … |

Keep the current fields readable for compatibility: `estimate`, `stderr`, `bound`,
`conf` as properties (`Base.getproperty`) with their current meaning for `:gurvits`
and documented meaning for the others. Certified bounds and stochastic error are
never merged into one field. A stochastic estimate below the certified lower bound
sets the status `:below_certified_lower_bound`. Add a `show` method in the style of
`PermanentPlan`.

### 4c. `:auto` for estimates

`permanent_estimate(A; method = :auto, maxwork, allow_random = true)`, per fine block
from Phase 1:

1. exact (`logpermanent`) if `plan` estimates the work within `maxwork`;
2. otherwise `:walk` if `allow_random` and `μ ≥ μ_min` (the walk is randomised, so
   `allow_random = false` skips it);
3. otherwise `:bethe` with its bracket for non-negative real blocks (and, once
   Phase 5 exists and `allow_random`, refined by `:sis` within the budget);
4. otherwise throw an `ArgumentError` naming the block and why no method applies.

For a `:walk` block of a non-negative real matrix, also compute
`permanent_bounds` for it, so the block carries a certified bracket alongside its
standard error (kept in separate fields). Combine blocks by summing logs and
bounds; the combined `logstderr` is the root sum of squares. The combined bracket
is finite only when every block has one; test that a mixed non-negative matrix
gets a finite bracket containing the exact value. Record the branch taken for every block (a vector of per-block records
in the struct). `plan(A)` reports the regime and μ.

**Acceptance.** A test forces each of the four branches; mixed matrices (one block
exact, one dominant, one general) combine correctly; existing `permanent_estimate`
tests still pass through the compatibility properties.

---

## Phase 5 — Unbiased sequential importance sampling (PermanentalNetworks v0.2)

> **Status (2026-12-14): implemented** (src/sis.jl, src/hafnian.jl,
> src/polynomial.jl). `:sis` is the paper's `local_threshold` variant (two-sided
> minimum degree, Local repair after every step, DM when the chosen scaled entry is
> below 0.33) run per fine block on the Sinkhorn-scaled block. `:auto` uses it for
> non-negative blocks that are neither exact nor dominant. Every estimate carries the
> certified bracket and is checked against it (`status`). Not done (optional): the
> Bethe-BP proposals of Chen & Liu and the Narang–Perkins correction, planned in
> "Phase 5 follow-ups" below. Hafnians use the Björklund–Gupt–Quesada power-trace
> formula with traces from matrix powers. The loop term of eq. (3.26) as printed in
> arXiv v3 is wrong (diag(2, 1) gives 2.5, not 2). The implemented term is derived
> from the paper's walk definition, checked by brute force, and agrees with The Walrus
> and Bulmer et al. (2021): see dev/notes/bgq-loop-hafnian.md.
>
> Later (2026-12-14, 9c99289):
> - **Allocations (issue #5).** A SIS trajectory allocates nothing. The
>   Dulmage–Mendelsohn filter reuses its buffers; it had allocated about 1.2 MB per
>   trajectory on a dense 40 × 40.
> - **Bracket check (issue #6).** It tolerates a few ulps, so exact blocks on a tight
>   bound are no longer flagged.

- `permanent_estimate(A; method = :sis)` for non-negative real matrices: Rasmussen's
  estimator with two-sided minimum-degree vertex ordering, proposals from Sinkhorn
  scaling refreshed adaptively, and Dulmage–Mendelsohn filtering triggered by the
  scale-product signal (Elbek, Manafi, Gürdal, Yıldırım & Kaya, arXiv:2608.15390;
  their code is at github.com/kamerkaya/the-quick-and-the-dead). Optional later:
  Bethe belief-propagation proposals repaired locally after each deletion (Chen &
  Liu, arXiv:2612.17129).
- Return the unbiased estimate, effective sample size, and self-normalised edge
  marginals. Check every estimate against the Bethe lower bound.
- Optional: the Narang–Perkins correction to the Bethe permanent (peeling
  near-isolated 2 × 2 blocks; arXiv:2608.31061).
- `permanental_polynomial(A)`: the coefficients `c_k` of `per(xI + A) =
  Σ_k c_k x^(n−k)` (the coefficients of `Zλ`), by evaluating `per(xI + A)` exactly
  at n + 1 integer points with the existing exact tiers and interpolating; exact
  types only.
- `hafnian(A)` and `loop_hafnian(A)` for symmetric matrices, exact, for the
  undirected matching partition function. They belong here: they are numerical
  kernels, and PermanentalNetworks.jl (Phase 2) calls `MatrixPermanents.loop_hafnian`.

## Phase 5 follow-ups — the two optional items (do not start unless asked)

Both are from preprints read on 2026-12-14. Neither changes a default until its
acceptance test is met. Order: 5e first (small, deterministic, and it can only tighten
a certified bound), then 5d.

### 5d. Belief-propagation proposals for SIS (Chen & Liu)

> **Status (2026-12-14): implemented** as `permanent_estimate(A; method = :sis,
> proposal = :bp)` (src/sis.jl: `_SISBP`, `_sis_gamma`, `_sis_bp_root`,
> `_sis_bp_trajectory!`, `_sis_bp_repair!`, `_sis_tail!`). The C6 check gives
> 0.8953 for γ = 3/4, the closed form 1/(1 + 5^(−4/3)). With every γ = 1, the root
> beliefs match `bethe_permanent` to 5e-6.
>
> Differences from the plan:
> - **The exact tail (K = 12) is in, not optional.** Without it, `:bp` lost to
>   `:sinkhorn` on every small block tried: ESS 1286/5000 against 5000 on a dense
>   10 × 10. Fractional BP with γ = 1 is poor on small residuals; on a lone 4-cycle
>   its beliefs go to 0 and 1. Re-solving BP to convergence after every step was
>   worse still (ESS 101). The paper's repair is not what fails.
> - **`:auto` uses `:bp`.** It won on every acceptance family (ESS per second, 2000
>   trajectories, 4 threads):
>
>   | family | `:sinkhorn` | `:bp` |
>   |---|---|---|
>   | banded n = 100 | 142 | 809 |
>   | banded n = 300 | 0.7 | 51 |
>   | cycle n = 200 | 90 | 200 |
>   | 3-regular n = 200 | 6.7 | 289 |
>   | grid 16 × 16 | 2.1 | 10.6 |
>   | random sparse n = 40–100, degree 4–64 | 40–1900 | 330–9500 |
>
>   `:sinkhorn` fell well below the value. On banded n = 100 it was 0.86 log units
>   (3.2 standard errors) below the exact value. On 3-regular n = 200 it was 14 log
>   units below the `:bp` estimate, whose standard error is 0.06. The grid failure the paper reports did not appear: the grid is the
>   weakest case, with an ESS of 13 out of 2000, but `:bp` still wins, and the exact
>   tail removes the heavy tails at the end of each trajectory. `:sis` keeps
>   `:sinkhorn` as its default, so existing results do not change.
> - The degree-1 and degree-2 contractions at the root were not done (see Phase 6).

Z. Chen and G. Liu, *Unbiased permanent estimation via wavefront belief
propagation*, arXiv:2612.17129v1 (10 Dec 2026; preprint). The paper declares AI help
with implementation, drafting and debugging. Statements below were read in the paper
text. Their benchmarks report 3.9× lower cost than Elbek et al. (our `:sis`) on 25
SuiteSparse cores and 11× on 32 held-out matrices.

**Method.** Replace the Sinkhorn-and-Local-repair proposal of `:sis` by fractional
cavity BP, carried along each trajectory and repaired locally.

- Messages `(a_e, b_e)` per edge on the Sinkhorn-balanced block B. Fixed point,
  eq. (4): `a_ij = f_ij / Σ_{k≠j} B_ik b_ik f_ik` and
  `b_ij = f_ij / Σ_{ℓ≠i} B_ℓj a_ℓj f_ℓj`, where `t_e = 1 + B_e a_e b_e` and
  `f_e = t_e^{−(1−γ_e)/2}`. The beliefs are `β_e = B_e a_e b_e / t_e`. Theorem 3.2:
  positive fixed points are exactly the interior minimisers of the Bregman-centred
  fractional Bethe free energy, eq. (2), which is convex.
- Edge weights γ_e, eq. (5), from a four-cycle score. `G4(e)` is the return
  probability of a 4-step non-backtracking walk starting along e. Its kernel is
  `P_(i→j),(j→k) = B_kj / Σ_{ℓ≠i} B_ℓj`, and the column analogue. It is computed once
  at the root from 2-hop wedges. With `h_e = min(1, √G4(e))`: γ_e = 1/2 if
  h_e ≥ 0.75, 3/4 if 0.25 ≤ h_e < 0.75, and 1 otherwise.
- Root: iterate (4) with log-domain damping 1/2 to residual 1e-5. The sweep cap is
  in Appendix B.1 (read it before implementing; 800 sweeps in their Table 8).
- Each step:
  - Pivot: the lowest-index vertex of minimum degree, as now.
  - Proposal, eq. (1): `q = (1−ε) p̂ + ε B_e / Σ B_e'`, with ε = 0.005. Here p̂ is
    normalised from the cavity scores `B_e b_e f_e` at a row pivot (`B_e a_e f_e` at
    a column pivot).
  - The ε-mixture makes the estimator unbiased whether or not BP converges
    (Proposition 3.1). Keep it unconditionally.
- Repair, Algorithm 2 (Appendix B):
  - Delete the chosen pair.
  - Run DM when `d ≥ 2` and `q(u) < 0.33`. This is our existing trigger and
    `_sis_filter!`.
  - Relax the boundary vertices from a FIFO queue, with a stamp for duplicates.
    Push a neighbour when its message moves by more than τ = 0.05 relative.
  - Stop after `B_t = max(32, 4|E_t|)` relaxed edges.
  - Clip messages to `[e^−35, e^35]`. For γ_e < 1, the update is
    `√(a_old f_e / D_e)`.
- Optional parts of their method, not needed for unbiasedness:
  - an exact subset-DP tail for the last K = 12 vertices, which needs an exact
    sampler: `2^K K` work per trajectory;
  - degree-1 and degree-2 contractions at the root.
  Start without them, with K = 0.

**Interface.** `permanent_estimate(A; method = :sis, proposal = :sinkhorn)`, with
`proposal = :bp` for this method. `:auto` keeps `:sinkhorn` unless the acceptance
test below says otherwise. `nsamples`, `seed`, `marginals`, the blocks and the
thread-count invariance work exactly as for `:sis`. Each trajectory starts from a
copy of the root messages: O(nnz) memory per task, not per trajectory.

**Tests.**
- The paper's weighted C6 example, Fig. 2a: matching products U = 2 and V = 10.
  The exact first-step probability is 0.83; they report 0.90 for γ = 3/4 and 0.43
  for 2-hop scaling. Pin our first-step proposal against these.
- Unbiasedness and coverage on the `:sis` families.
- Thread invariance; an allocation test for the repair loop; JET.
- The fixed point (4) agrees with `bethe_permanent`'s beliefs when every γ_e = 1.

**Acceptance.** Measure ESS per second against `:sinkhorn` on:
- weighted banded matrices (n = 100 to 300, including the slow connected banded
  n = 300 case from Phase 5);
- weighted cycles;
- 3-regular graphs;
- a 16 × 16 weighted grid. The paper reports a failure there: heavy tails that a
  uniform γ = 3/4 avoids.

Make `:bp` the `:auto` choice only for the families where it wins, and document the
grid failure.

### 5e. Narang–Perkins correction to the Bethe lower bound

> **Status (2026-12-14): implemented** in `permanent_bounds` (src/approx.jl,
> `_np_lower`). It is exact on disjoint weighted 4-cycles. On 16 × 16 gadget chains
> it is within 1e-4 of the exact value, where plain Bethe is 5.5 below. On 150
> noisy 4-cycle-rich test matrices it never exceeds the permanent. On banded
> matrices it costs about 2 extra Bethe solves (n = 300: 3.4 s against 1.5 s).
> Differences from the plan:
> - It is not added to `BethePermanent`. That struct stays the plain Bethe result;
>   the corrected bound lives in `permanent_bounds`, and through it in the brackets
>   of `permanent_estimate`.
> - λ = ∞ is tried as well, and repeated families are skipped.
>
> Anari's paired certificate (arXiv:2608.28031, Theorem 6) is a possible later
> addition: see Phase 6.

I. Narang and W. Perkins, *Structural corrections to the Bethe approximation of the
permanent*, arXiv:2608.31061v1 (31 Aug 2026; preprint). The paper declares AI help
with checking proofs and with one lemma. An independent result is N. Anari, *Beyond
the Bethe approximation of the permanent*, arXiv:2608.28031: read it first.

**What it gives here: a better certified lower bound.** Their Algorithm 2 is as
follows. Take a vertex-disjoint family C of 2 × 2 blocks
`Q = ({ℓ₁, ℓ₂}, {r₁, r₂})` whose four entries are all positive. For each block:
- the orientation weights are `U = A_ℓ₁r₁ A_ℓ₂r₂` and `V = A_ℓ₁r₂ A_ℓ₂r₁`;
- the correction factor is `s = 1 + min(U, V)/max(U, V)`;
- delete one edge of the lighter orientation, the one with the smaller Bethe
  belief;
- divide the entries from ℓ₁ and ℓ₂ to columns outside `{r₁, r₂}` by s.

Call the result H. Then `(Π s_Q) per(H) ≤ per(A)`, by eq. (3.2) and the flip-orbit
argument, and `Bethe(H) ≤ per(H)`. So

```
log per(A) ≥ Σ log s_Q + loglower(H)
```

for **any** such family: the proof of (3.2) does not use admissibility. The bound
is therefore certified whatever λ and τ are. It is exact for disjoint unions of 4-cycles,
where the plain Bethe ratio is 2 per block.

**What it does not give.** Theorems 1.6–1.7 give a `(√2 − ε)ⁿ` approximation, but
ε, λ and τ are absolute constants the paper does not compute. Do not tighten the
Bethe upper bound with it.

**Implementation.**
1. Run `_bethe` on A to get the beliefs P*.
2. Candidate blocks: for each row, take its two columns of largest belief. Two rows
   whose top-2 column pairs are the same form a candidate. This gives O(n)
   candidates, against the paper's O(n⁴) search.
3. Score each candidate by `g = log s` and by its leakage (Definition 1.5: the
   belief mass leaving the block's two rows and two columns). For λ in
   (0.05, 0.1, 0.25, 0.5), keep the candidates with leakage at most λ. Choose
   greedily by g, vertex-disjoint, as in eq. (1.8).
4. For each λ: build H, run `_bethe` on H, and form the bound above. Keep the best
   over λ and the plain Bethe bound. Every candidate bound is valid, so taking the
   maximum is valid.
5. Use it in `permanent_bounds` (lower bound, under `bethe = true`) and add it to
   `BethePermanent` as a separate field. `logvalue` stays the plain Bethe value. It
   also tightens the certified bracket that `:sis`, `:walk` and `:auto` estimates
   are checked against.

**Tests.**
- A disjoint union of weighted 4-cycles: the bound equals the exact value.
- Their Fig. 1 gadget chain (weighted 2 × 2 gadgets on a long cycle): a large gain
  over plain Bethe.
- Random families from the Phase 3 acceptance set: the lower bound never exceeds
  the exact value and is never below the old bound.
- Thread invariance: everything stays sequential.

**Acceptance.** The bound is certified on every test. It improves the lower bound
on 4-cycle-rich matrices, and costs at most about 5 Bethe solves.

## Phase 6 — Later (do not start unless asked)

- Sparse input that stays sparse for Bethe, walk and SIS (SparseArrays as a weak
  dependency with an extension); `_dense_wide` remains for exact methods. Specified
  in 6a below.
- Minors for the frontier and treewidth methods (reverse pass over the dynamic
  programme).
- A reference implementation of the Õ(n³ε⁻²) Markov-chain FPRAS (Chen, Guo, Vigoda &
  Yang, arXiv:2609.20717 v2).
- Anari's paired certificate (arXiv:2608.28031, Theorem 6): a further tightening of
  the lower bound of `permanent_bounds`, beyond the 2 × 2 corrections of 5e.
- Chen & Liu's degree-1 and degree-2 contractions at the root of the `:bp`
  proposals (arXiv:2612.17129), left out of 5d.

### 6a. Sparse input

> **Status (2026-12-14): implemented** (src/storage.jl,
> ext/MatrixPermanentsSparseArraysExt.jl, src/approx.jl, src/sis.jl, src/walk.jl,
> src/estimators.jl), as specified below. Measured results:
> - Bounds, Bethe, Sinkhorn, dominance, SIS (both proposals, with marginals) and
>   `:auto` give bit-identical results for dense and sparse input in randomised
>   tests (including stored zeros, permutations, signed entries and refusals).
>   The sparse walk covers the exact value as the dense one does.
> - Memory at n = 10⁵ (tridiagonal) is 260 to 1900 bytes per nonzero for every
>   method.
>
> Found on the way:
> - **The 5e correction made its matrix H dense.** Each extra Bethe solve then built
>   an n × n belief matrix: 80 GB at n = 10⁵, and the bounds ran out of memory. H
>   now keeps the input's sparseness, and the bounds on a sparse 10⁵ matrix take
>   2 s instead of 25 s.
> - **A large SIS estimate is dominated by its certified bracket.** At n = 10⁵,
>   two trajectories take 400 s: the Bethe solves to 1e-10, plus the 5e corrections.
>   This is not a sparse issue (a dense matrix that size could not be stored), but a
>   cheaper bracket option for huge blocks may be worth planning.

**Specification (as planned).**

**Why.** PermanentalNetworks.jl works with `I + λA` for networks of 10⁴ to 10⁶
nodes, stored as `SparseMatrixCSC`. Every non-exact method already works on the
nonzeros internally (`_Support` is CSR and CSC), but each is reached through a
dense n × n matrix: the log matrix of `_nonnegative_support`, the dense
decomposition, the result matrices (`beliefs`, `S`, `marginals`), the walk's n × n
alias tables and the `Matrix(A)` copy of `permanent_estimate`. At n = 10⁵ one
such matrix is 80 GB.

**Scope.** `SparseMatrixCSC` input to `permanent_bounds`, `bethe_permanent`,
`MatrixPermanents.sinkhorn`, `MatrixPermanents.dominance` and
`permanent_estimate(method = :bethe, :sis, :walk, :auto)` runs in O(nnz) memory
and returns sparse n × n results. The exact methods (`permanent`, `logpermanent`,
`permanent_minors`, `plan`) keep `_dense_wide`. `:gurvits` stays dense: its
samples are dense matrix products.

**Design.**
- **No SparseArrays in the core.** The core reads a matrix through two internal
  hooks:
  - `_foreach_stored(f, A)` calls `f(i, j, x)` for every entry that may be
    nonzero. The generic method scans all n² entries.
  - `_result_matrix(A, n, I, J, V)` builds an n × n result. The generic method
    returns a dense `Matrix{Float64}`.

  The package extension `MatrixPermanentsSparseArraysExt` (SparseArrays as a weak
  dependency) adds methods for `SparseMatrixCSC`: `nzrange` iteration, skipping
  stored zeros, and `sparse(I, J, V, n, n)`.
- **One CSR builder.** Entries are bucketed by row and sorted by column, so the
  edge order is the dense order whatever the input. `_fine_decomposition` gets a
  CSR form, which the dense form calls.
- **Same values as dense input.**
  - Bounds, Bethe, Sinkhorn and SIS: identical, bit for bit. The edge order, and
    every sum over it, is the same.
  - `:auto`: identical when no block uses the walk.
  - The walk: identical in distribution, but not in its samples. Sparse alias
    tables draw from a row's nonzeros, a different stream use from the dense n × n
    tables, which stay as they are so that pinned values do not change.
- **Pieces.**
  - `_np_lower` uses the edge-indexed beliefs and support instead of dense
    `LA`/`P`.
  - `_sis_graph` is built from a `_Support` (the dense method stays, for tests).
  - The walk gets CSR alias tables. A row's table has one slot per nonzero, and
    the slot of `π(v)` means stop.
  - `_dominance` reads the CSR, and the transpose is the CSC.
- **The `:auto` cost model is dense** (frontier plans, repeated columns,
  treewidth). A sparse block of at most `SPARSE_PLAN_MAX` = 2048 rows is densified
  for planning and the exact value. A larger block is never computed exactly: it
  goes to the walk, then SIS (or Bethe). The docstring says so, and points to
  `permanent(Matrix(A))` for an exact value.
- `BethePermanent.beliefs`, the `S` of `sinkhorn`, and `PermanentEstimate.marginals`
  become `AbstractMatrix{Float64}` fields (dense for dense input).

**Tests.**
- Dense and `sparse` input give identical results for bounds, Bethe, Sinkhorn,
  SIS (both proposals, with marginals) and `:auto` without walk blocks. The test
  families include block-triangular, permuted, no-perfect-matching and explicit
  stored zeros.
- The sparse walk matches the exact value and covers it as the dense walk does.
- n = 10⁵ banded and random sparse matrices run in O(nnz) memory, checked with
  `@allocated` against a multiple of nnz.
- Aqua (the extension loads), JET on the sparse paths, and zero allocations in
  the sparse walk step.

## References to add to `docs/src/refs.bib`

- Hopcroft & Karp (1973), SIAM J. Comput. 2(4) 225–231.
- Tarjan (1972), SIAM J. Comput. 1(2) 146–160.
- Dulmage & Mendelsohn (1958), Canad. J. Math. 10, 517–534.
- Sinkhorn & Knopp (1967), Pacific J. Math. 21(2) 343–348.
- Linial, Samorodnitsky & Wigderson (2000), Combinatorica 20(4) 545–568.
- Vontobel (2013), IEEE Trans. Inf. Theory 59(3) 1866–1901, doi:10.1109/TIT.2012.2227109.
- Gurvits (2011), arXiv:1106.2844.
- Anari & Rezaei, SIAM J. Comput. 54(4) (2025) FOCS19-81–101, doi:10.1137/19M1306142.
- Dong & Jain (2026), arXiv:2609.02017.
- Mann (2026), arXiv:2611.33485.
- Rasmussen (1994), Random Struct. Algorithms 5(2) 349–361.
- Elbek et al. (2026), arXiv:2608.15390.

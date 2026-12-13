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
> Bethe-BP proposals of Chen & Liu and the Narang–Perkins correction. Hafnians use the
> Björklund–Gupt–Quesada power-trace formula with traces from matrix powers. The loop
> term as extracted from eq. (3.26) is wrong for diag(2, 1); the implemented form is
> derived from the paper's walk definition and checked by brute force.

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

## Phase 6 — Later (do not start unless asked)

- Sparse input that stays sparse for Bethe, walk and SIS (SparseArrays as a weak
  dependency with an extension); `_dense_wide` remains for exact methods.
- Minors for the frontier and treewidth methods (reverse pass over the dynamic
  programme).
- A reference implementation of the Õ(n³ε⁻²) Markov-chain FPRAS (Chen, Guo, Vigoda &
  Yang, arXiv:2609.20717 v2).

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

# Tutorials for MatrixPermanents.jl: coverage audit and plan

Status: **plan agreed** (2026-12-11): the six tutorials of §2 and the usage examples of §3;
decisions in §5. All done: usage examples and T1–T6.

## 1. What the worked examples cover

The five examples (`examples/*.jl`, Literate scripts → executed docs pages and notebooks)
are *research applications*: each answers a question from a field and checks the answer
against a closed form or a published count. They teach the domain more than the package.

| Feature | boson | Kekulé | dimers | order stats | DVI |
|:--|:-:|:-:|:-:|:-:|:-:|
| `permanent(A)`, `permanent(T, A)` | ✓ | ✓ (BigInt) | ✓ (BigInt) | ✓ | ✓ |
| Rectangular (m < n) | | | | | ✓ |
| `Int` overflow → `OverflowError`, `Int128` | | | | | |
| `BigInt` | | ✓ | ✓ | | ✓ |
| `Rational` | | | | ✓ | ✓ |
| Gaussian integers, `Bool` | | | | | |
| Custom ring types, `exact_halving` | | | | | |
| `Float64` / `ComplexF64` | ✓ | | | ✓ | ✓ |
| `Float32`, `Float16` | | | | | |
| Cancellation in floating point | | | | ✓ | ✓ |
| `:ryser`, `:glynn`, `:naive` by name | | | | | |
| `:dft` (exact cross-check) | | | | | |
| Block decomposition | | | | | ✓ |
| `:multiset` / `:multiset_dp` (repeated columns) | (✓, text) | | | ✓ | (twins) |
| `:frontier` (sparse, banded) | | ✓ | ✓ (implicit) | | |
| Hidden bands (row/column permutations) | | | | | |
| `:treewidth` (tree-like sparsity) | | | | | |
| Threads and determinism | | | | | |
| GPU `backend` | | | | | |
| Refusals (method limits, `ArgumentError`) | | | | | ✓ |
| Timing, size limits, choosing a method | ✓ | ✓ | ✓ | | |

**Gaps.**

1. No *getting-started* page: the README and the `permanent` docstring are the only
   introduction. Nothing explains the m > n convention (the transpose is used: a 3×2
   matrix gives per(Aᵀ)), the empty matrix (per = 1), or how the result type follows
   the input.
2. The exact-integer story is told only through `BigInt`: no example shows the default
   `Int` result, the `OverflowError`, `permanent(Int128, A)`, Gaussian integers, `Bool`,
   or a user-defined ring (the tests' ℤ/8ℤ type) with `exact_halving`.
3. `:treewidth` (phases 0–4) has no example at all, and nothing shows that a band hidden
   by permutations is recovered.
4. Threads, determinism and the GPU backend appear only in the README and the docstring.
5. No page says how to *choose*: which sizes are feasible, what each method costs, when
   to pass `method` explicitly. A dense 40×40 with `method = :glynn` is accepted (the
   limit is 62 columns) and then runs for hours; nothing warns about that.
6. There is no public way to see what `:auto` chose (only internals such as
   `_select_exact`), which a tutorial on structure needs.

## 2. The tutorial series

Tutorials teach the *package*, with small matrices whose answers can be checked by hand
or by a second method. Each one is a Literate script, like the examples, so the docs page
and the notebook come from one source; every numerical claim is an executed `@assert`
(or a printed comparison) against a closed form or an independent method, as the
examples do. Budget: under about 20 s per tutorial in the docs build.

### T1. Getting started

*For:* anyone new to permanents or to the package.

* Definition and two by-hand checks: per([a b; c d]) = ad + bc, the all-ones n×n
  matrix gives n!, a permutation matrix gives 1; contrast with `det`.
* `permanent(A)` and `permanent(T, A)`; the result type follows the input (`Int` →
  `Int`, `Rational` → `Rational`, `Float64` → `Float64`).
* Rectangular matrices: m < n sums over injective maps (`[1 2 3; 4 5 6]` → 58); m > n
  uses the transpose; the 0×n matrix gives 1.
* What sizes are feasible: dense n ≈ 30 on a laptop (2ⁿ terms); structured matrices go
  far beyond (pointer to T4).
* `method` and `threads` keywords in one paragraph; pointers to T2–T6.

### T2. Exact arithmetic

*For:* combinatorics, counting, anyone who needs a certified integer.

* Default `Int`: correct while it fits, `OverflowError` when it does not
  (`ones(Int, 21, 21)`: 21! > typemax). Fix with `permanent(Int128, A)` or
  `permanent(BigInt, A)`; why the error is never a wrong number (a priori bound, wrapping
  accumulators, multi-modular tier — one paragraph, link to Algorithms).
* Rationals (`1//2` …), Gaussian integers (`Complex{Int}`), `Bool`.
* A user-defined commutative ring (ℤ/8ℤ as in the tests): what methods must be defined,
  why Glynn needs exact halving, and `MatrixPermanents.exact_halving`.
* `method = :dft` as an independent cross-check: same value from different algebra.
* Checks: derangement numbers (per(J − I) = !n), Fibonacci numbers from the
  tridiagonal all-ones matrix, n! from the all-ones matrix.

### T3. Floating point and accuracy

*For:* physics, statistics, anyone with real or complex data.

* `Float64`, `ComplexF64`, `Float32`; results match exact rationals on small cases.
* Cancellation: Ryser and Glynn are alternating sums. Show a matrix whose entries span
  many orders of magnitude, where `Float64` loses digits; compare with the exact value
  of the same `Float64` entries (`Rational{BigInt}.(A)`).
* Cancellation-free methods for nonnegative matrices: `:multiset_dp` (repeated columns),
  `:frontier` and `:treewidth` (sparse): full relative accuracy.
* A practical recipe: estimate the error by recomputing exactly on rationals, or by
  comparing two methods; when to rationalise the input.

### T4. Structure and `:auto`

*For:* users with large sparse or structured matrices.

* What `:auto` looks for, one section each, with a check and a timing:
  * blocks (a block-diagonal matrix: per = product of the blocks' permanents);
  * repeated columns (the multiplicity formula; order-statistics flavour);
  * bands (`:frontier`, linear in n): a 300×300 band, and the same band with rows and
    columns shuffled — same value, same speed (Cuthill–McKee);
  * tree-like sparsity (`:treewidth`): an arrowhead with its closed form
    per = Π dᵢ + Σ rⱼ cⱼ Π_{i≠j} dᵢ, where `:frontier` refuses; a chain of dense blocks.
* When to pass `method` yourself, and what the refusals mean (`:frontier` with more than
  64 open columns, `:treewidth` with bags over 64 vertices, Gray-code methods over 62
  columns) — and that a feasible dense method can still take hours.
* Needs a way to *show* the choice (see open questions).

### T5. Performance: threads, determinism, many small permanents

*For:* simulations (boson sampling, Monte Carlo) and benchmarking.

* `threads = true` by default; results are bitwise identical for any thread count
  (demonstrate with `Threads.nthreads()` and `reinterpret(UInt64, …)`).
* Many small permanents: the single-allocation Glynn kernel for n ≤ 8 and the cost of a
  call; batching over a loop; `threads = false` inside an outer `Threads.@threads`.
* Timing properly (`@time` after a warm-up, or BenchmarkTools), and the 2ⁿ growth:
  measured times for n = 20…28 on the docs machine, printed rather than asserted.

### T6. GPUs

*For:* users with a CUDA or Metal GPU and wide exact integers.

* `using CUDA` / `using Metal`, then `permanent(A; backend = …)`; supported element
  types; why the result equals the CPU result (multi-modular kernel); `Float64` only on
  backends that have it, and why consumer cards gain little for floats.
* Not executed in the docs build (no GPU there): code shown as plain blocks, with output
  recorded from a real run on the RTX 3080 laptop, dated.

## 3. Usage examples in the reference documentation

Tutorials explain; the reference pages should *show*. Short, task-oriented examples
next to what they document, all as `jldoctest` blocks, so the docs build checks them
against the code on every run (the build already runs doctests; the existing five in
the `permanent` docstring and the quick start on the home page pass).

Today the `permanent` docstring shows only the basics (2×2, n!, a rectangular case,
rationals, `BigInt`), and the API page is just the two docstrings. Missing: every
keyword, most element types, overflow, structure, refusals.

* **`permanent` docstring, "Examples" in a few labelled groups** (each a handful of
  doctest lines, all fast):
  * *Result types:* `Int`, `Bool`, `Complex{Int}`, `Rational`, `Float64`, and
    `permanent(T, A)`.
  * *Shapes:* m < n, m > n (equals the transpose), the empty matrix.
  * *Overflow:* `permanent(ones(Int, 21, 21))` throws `OverflowError`;
    `permanent(Int128, …)` and `permanent(BigInt, …)` give 21!.
  * *Choosing a method:* `method = :ryser`, `:glynn`, `:dft` agree on an integer matrix;
    an unknown method lists the valid ones.
  * *Structure:* a 200×200 tridiagonal all-ones matrix (Fibonacci, `:frontier`), a
    1000×1000 arrowhead (closed form, `:treewidth`), each under a second.
  * *Threads:* `threads = false` gives the same value, bitwise.
  * *Refusals:* `method = :frontier` on a dense 70×70 matrix (`ArgumentError`, with the
    message); a backend without `Float64` (shown as text only: no GPU in CI).
  Keep the docstring readable: the long prose stays as it is, the examples group at the
  end, and each group is two to five lines.
* **`exact_halving`**: an example opting a custom number type in, and the effect
  (`:glynn` refused before, accepted after) on a toy type defined in the doctest.
* **API page, "How do I …?"**: a cheat sheet above the docstrings, one doctest each,
  linking to the tutorial that explains it: get an exact integer without overflow; get a
  floating-point value; compute a rectangular permanent; force or forbid a method; turn
  off threads; check a floating-point result; use a GPU (text only).
* **Home page**: a "Tutorials" list next to the "Examples" list.
* Optional: run the doctests in the test suite too (`Documenter.doctest`), so a failing
  usage example shows up in `Pkg.test()` and not only in the docs job.

## 4. Infrastructure

* `examples/tutorials.jl` (or a `TUTORIALS` list next to `EXAMPLES` in
  `examples/examples.jl`); `docs/make.jl` gains a "Tutorials" section before
  "Examples"; `examples/make_notebooks.jl` builds both lists.
* T6 is a hand-written Markdown page (not Literate), since it cannot run in CI.
* Order of writing: the usage examples of §3 first (small, and they fix the reference
  pages), then T1, T2, T4 (shows off the new work), T3, T5, T6.
* After T4: consider one research example that uses `:treewidth` for real (candidate:
  branched cata-condensed benzenoids, or another tree-like molecular graph — measure
  first whether `:auto` picks it).

## 5. Decisions (2026-12-11)

1. **`MatrixPermanents.plan(A)`**: added (public, not exported; `src/plan.jl`). It runs
   the same selection as `permanent` and returns a `PermanentPlan`: method, arithmetic,
   result type, cost and a rough time, the candidates `:auto` compared, and the
   structure (nonzeros, distinct columns/rows, frontier width, treewidth), with the
   blocks' own plans. Measured times are within about 0.8–5× of `cost × 75 ps` on this
   machine (dense methods within 20 %, the structured DPs less accurate).
2. **Hopeless explicit requests:** document only, no warning; `plan` shows the cost
   (a dense 40×40 `:glynn` is about 19 hours).
3. **Location:** `examples/`, the same Literate and notebook pipeline, a separate
   "Tutorials" section in the docs.
4. **T6:** a recorded, dated GPU run (RTX 3080 laptop, CUDA).

Done: §3's usage examples in the `permanent` docstring and the API page's "How do I …?"
table, both doctested. T1 done (docs section "Tutorials", notebook). T2 done
(`examples/exact_arithmetic.jl`); writing it found two bugs for types that opt in to
exact halving, fixed with tests: rectangular Glynn divided by (n-m)!, which can be zero
(e.g. GF(7)), and the Nijenhuis–Wilf finish multiplied by an `Int`. It also documents
semirings (max-plus) with the subtraction-free methods. T4 done
(`examples/structure_and_auto.jl`). T3 done (`examples/floating_point.jl`); writing it
found that square float matrices with columns of different scales lost every digit in
Ryser/Glynn (relative errors up to 1e68): fixed by power-of-two equilibration
(`_equilibrate`, `EQUILIBRATE_MIN_SPREAD`). T5 done (`examples/performance.jl`):
thread speed-ups recorded on this machine (the CI docs job runs on one thread). Seen:
plan's times run 2–3× short here for exact integers. Calibrated (calibrate.jl plus a
K-fit of the modular tier): the relative constants are close to the M1's (modular
10.5 + 0.82·K vs 9.0 + 0.68·K). On the benchmark matrices, one thread, this machine
matches the M1 for Float64 and is 1.5× (0/1) to 1.8× (62-bit) slower for integers; the
model itself is 1.4× short on the M1 for integer kernels. Constants kept; x86 values
recorded in thresholds.jl; plan docstring says the time is M1-specific.
T6 done (`docs/src/gpus.md`, hand-written: output recorded on the RTX 3080 laptop,
2026-12-11, no notebook).

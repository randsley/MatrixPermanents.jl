# Plan: CPU multi-modular `:multiset`

Status (2026-11-29): **done**. This was the follow-up flagged in `gpu-structured.md`.

## Outcome

* Implemented as planned (`_mod_multiset_block_sum`, `_mod_multiset_sum`,
  `_run_modular_multiset` in src/structured.jl; pipeline branch and cost model in
  src/pipelines.jl), with one addition: the binomial product is carried along the walk
  and updated by precomputed modular ratios C(μ, s±1)/C(μ, s)
  (`_mod_binomial_ratios`). Re-multiplying every inner binomial per term made a term
  1.5× dearer than a dense step at K = 24, and far worse at K = 4. A term now costs
  2.3–2.7 ns, against 2.7 ns for a dense Glynn step, so `MULTISET_DIGIT_COST` needed
  no refit.
* M1, BigInt results, 8 CPU threads (was → now), against the GPU:
  * 15 classes ×2, n = 30, ±2^40: 61 s → 1.50 s (GPU 1.51 s);
  * 10 classes ×3, n = 30, ±2^20: 4.9 s → 0.071 s (GPU 0.055 s);
  * J_50: 0.9 ms (GPU 1.1 ms).
* At 128 bits, wrapping Int128 stays 5–7× faster than 4–8 primes, and the cost model
  already picks it (2.2 against 11.7–14.4), so no change was needed there.
* GPU follow-up, done: the extension kernel now takes the same ratio tables and carries
  the binomial product in a register. M1 GPU: 1.51 → 1.04 s, 0.055 → 0.042 s, and
  0.110 → 0.074 s (0/1 case), i.e. 1.3–1.5× faster than 8 CPU threads.

## Original plan

## Problem

On the CPU, `:multiset` runs in wrapping `Int64`/`Int128` when the result fits in 128
bits, and in BigInt (GMP) otherwise. That GMP fallback is the slow part. Example: 15
column classes ×2 at n = 30, entries ±2^40, takes 61 s on 8 CPU threads against 1.6 s
on the M1 GPU, which uses the multi-modular series.

## Already in place

* **`_mod_multiset_setup(A, K)` → `ModMultiset`** (src/structured.jl, built for the
  GPU). It holds the residues of the class columns `C[k,i,d]`, the binomials
  `binom[k, boff[d]+s+1]` and the weights `w[k,t+1]`, plus the skip mask and the
  orientation choice.
* **`_mod_update_product!` / `_mod_update!`** (src/modular.jl). They take a
  `D::Array{UInt32,3}` laid out (lanes, rows, columns) — the same layout as
  `ModMultiset.C` — so a multiset step is `_mod_update_product!(op, v, S.C, d, pa, pb, L)`
  with no new kernel code.
* **`_multiset_layout(μ)`**: the block layout (outer = most repeated classes), which
  depends only on the multiplicities.
* **`_mod_finish(S, :multiset, …)`**: CRT with no normalisation.

## Steps

1. **Kernel: `_mod_multiset_block_sum(S, b, LD)`** (src/structured.jl). The CPU
   counterpart of `_multiset_mod_kernel!`, organised like `_mod_block_sum`, with lanes as
   the inner contiguous SIMD loop.
   * Decode the outer digits from `b` (mixed radix). Add `s_d · C[:,:,d]` into
     `v::Matrix{UInt32}(K, m)`, and form `coef[k] = Π binom`.
   * Walk the inner digits with Algorithm H. The focus pointers, directions and digits
     are scalar control shared by all lanes. Each step is one `_mod_update_product!`
     (`_addm` or `_subm`), or `_mod_update!` where the weight is skipped.
   * Term: `c[k] = mulm(w[k,t+1], coef[k])`; then for each inner heavy digit h,
     `c[k] = mulm(c[k], binom[k, boff[h]+s[h]+1])`; then
     `acc[k] = addm(acc[k], mulm(c[k], pa[k]))`.
   * Allocate the temporaries once per block. Nothing allocates per term.

2. **Driver: `_mod_multiset_sum(S, threads)`**: the same blocks, task distribution and
   fixed-order lane-wise `_addm` reduction as `_multiset_sum` / `_mod_sum`. Each block
   gets its own temporaries.

3. **Pipeline** (src/pipelines.jl, `_permanent_exact`)
   * When `alg === :multiset && bits == 0 && K !== nothing`, call
     `_run_modular_multiset(A, K, threads)` (setup → sum → finish, mirroring
     `_run_modular`).
   * Keep K padded to a multiple of 4 (CPU SIMD).
   * GMP remains only beyond the prime table (bound > 2^126900).

4. **Cost model**
   * `_structured_width_cost(:multiset, 0)`: replace `BIGINT_COST` with
     `MOD_BASE_COST + MOD_LANE_COST·K`, as for the dense wide tier. K is passed as an
     argument so the cost closure stays type-stable.
   * Measure one modular term with repeated classes, and refit `MULTISET_DIGIT_COST`
     (now 2.0) if a binomial `_mulm` per lane changes it. Constants are in
     src/thresholds.jl.

5. **Tests**
   * **Residue-level agreement:** `_mod_multiset_sum(S, false)` ==
     `_mod_multiset_sum_backend(KernelAbstractions.CPU(), S)` for the same setup. This is
     also the residue reference the GPU tests currently lack.
   * **Against the definition and the reference:**
     * random repeat patterns (integer, Gaussian, rational) against
       `permanent(big.(A); method = :ryser)`;
     * wide entries (about 2^200);
     * per(J_60) = 60!;
     * rectangular matrices (zero-weight tail).
   * **Threads and layout:** the result is the same for any thread count and for forced
     small blocks.
   * **Selection:** `:auto` picks `:multiset` for a wide repeated-column case that it
     previously sent elsewhere.
   * **Hot loop:** an allocation test for `_mod_multiset_block_sum`.
   * **Type stability:** a wide repeated-column matrix in the JET list. Run on Julia 1.13
     and on the 1.10 LTS, since the last structured change needed a 1.10-specific fix.

6. **Measure and document**
   * Re-time on CPU and GPU:
     * 15 classes ×2 at ±2^40 (CPU now 61 s);
     * 10 classes ×3 at ±2^20 (CPU now 4.9 s);
     * J_50.
   * Expectation, unmeasured: about the dense ratio, i.e. the GPU about 2× faster than 8
     CPU threads, which would put the CPU near 3 s and 0.1 s for the first two cases.
   * Update docs/src/algorithms.md (tier list, multiset section), the thresholds
     comment, and `gpu-structured.md` (mark the follow-up done, revise the ratios).

## Out of scope

* `:multiset` within 64/128 bits stays on wrapping `Int64`/`Int128`. Check that the
  Int128 case doesn't lose to the modular path. If it does, the cost model will choose
  modular, with no code change needed.

## Risks

* **Few lanes:** at K = 4–8 the per-step fixed overhead is a larger share. This only
  matters at modest widths, where Int128 usually wins anyway.
* **Binomial multiplies:** each term costs one `_mulm` per lane for every inner class
  with multiplicity > 1. Choosing the most repeated classes as outer (the existing
  layout rule) keeps that count low.

## Effort

About half a day, including the 1.10 run and the docs.

# Structure-aware methods on the GPU

Status (2026-11-29). With `permanent(A; backend)`, block decomposition and `:multiset`
run on the accelerator (exact multi-modular arithmetic, KernelAbstractions extension).
`:frontier` is CPU-only. This note records why, what was built, the measurements, and
what remains.

All three methods would use the same residue lanes as the dense GPU kernel: 31-bit
primes in 32-bit Montgomery arithmetic, with CRT on the CPU. Exact inputs need no change
of formula, because the division-free Ryser forms are exact modulo p. Floating-point
inputs would first need the float GPU kernel (see `gpu-floats.md`).

## 1. Block decomposition — done

* **What.** `_permanent_backend` (src/api.jl) splits the matrix into connected
  components with `_components` under `method = :auto`, exactly as the CPU path does.
  The result is zero if some component has more rows than columns. Otherwise the
  product of the factors is taken in a wide type and range-checked once.
* **Where each block runs.** Components with at most `BACKEND_CPU_MAX_N = 16` columns
  run on the CPU, where their 2^15 terms take well under a millisecond, less than one
  device launch. Larger components run on the device. Every path is exact, so where a
  component runs does not affect the result.
* **Measured (M1, 8-core GPU).** Two shuffled 24×24 blocks with entries ±2^62: GPU
  0.79 s against 1.62 s on 8 CPU threads (2.0×). That is the same ratio as one dense
  block, as expected.

## 2. `:multiset` (repeated columns or rows) — done

* **Setup on the CPU.** `_mod_multiset_setup` (src/structured.jl) builds the Ryser form
  of the multiset series in BigInt, in the better orientation (Aᵀ for repeated rows),
  and reduces it to Montgomery residues: class columns `C[k,i,d]`, binomials
  `binom[k, boff[d]+s+1]` and weights `w[k,t+1]`, with a skip mask where the integer
  weight is zero (rectangular t > m).
* **The kernel.** `_multiset_mod_kernel!` (ext/) has one work-item per (lane, block).
  Classes are sorted by increasing multiplicity. The "outer" classes (the largest ones)
  are decoded from the block number in mixed radix, which gives the starting v, t and
  binomial product. The work-item then walks the inner classes in the reflected
  mixed-radix Gray code (Knuth, TAOCP 4A §7.2.1.1, Algorithm H), with focus pointers,
  directions and digits in private arrays. Inner classes are chosen to give at most
  2^12 terms per work-item. Each term multiplies in the binomials of the inner classes
  with μ > 1. (Since replaced by a running product updated with modular ratio
  tables; see `cpu-modular-multiset.md`.)
* **Choice under `:auto`.** With a backend, `_backend_choice` picks the multiset series
  or dense Glynn by the CPU cost model (`_multiset_cost` against `_base_cost(:glynn)`).
  Both run in the same lanes, so the comparison is fair.
* **Measured (M1).**
  * 10 classes ×3, n = 30, entries ±2^20: GPU 0.055 s, CPU 4.9 s.
  * 15 classes ×2, n = 30, entries ±2^40: GPU 1.6 s, CPU 61 s.
  * 15 classes ×2, n = 30, 0/1 entries: GPU 0.15 s, CPU 0.11 s. The CPU is faster here
    because the result fits Int128.
* **Caveat on those ratios.** The 38–90× ratios were a CPU gap, not GPU speed. On the
  CPU, wide-integer `:multiset` then ran in BigInt (GMP). **Done since:** the CPU
  multi-modular multiset (`cpu-modular-multiset.md`). On 8 CPU threads the first two
  cases now take 0.071 s and 1.50 s. The CPU sum is also the residue-level reference in
  the GPU tests. The GPU kernel now carries the binomial product with the same ratio
  tables (0.042 s and 1.04 s), so the GPU is 1.5–1.8× faster than 8 CPU threads.
* **When it is worth it.** Only when Π(μ_k + 1) is large (about 10^6 terms or more).
  J_60 has 61 terms and takes microseconds on the CPU.

## 3. `:frontier` (sparse and banded) — not done; recommendation: CPU threads first

* **Why it is a poor fit.** The algorithm is a layer-by-layer dynamic programme over a
  data-dependent set of states (bit masks of used open columns) in a hash table. Each
  row, every state is expanded by each nonzero in the row, and duplicates are merged.
* **What a GPU version needs.** Per row and lane:
  1. expand the states into (mask, value) pairs, one work-item per (state, nonzero);
  2. merge equal masks: either sort by key and reduce by key (AcceleratedKernels.jl
     provides GPU sort; reduce-by-key would be hand-written or taken from a library),
     or insert into a GPU open-addressing hash table with atomic add modulo p;
  3. compact into the next layer.

  That is one to three kernel launches per row, plus device memory for two layers of
  states × lanes.
* **When it would pay.** Only when a layer has about 10^5–10^6 states or more, i.e.
  frontiers of about 20–25 columns or wider. Typical banded inputs have hundreds to
  thousands of states per layer. A 200×200 matrix of bandwidth 4 takes 2 ms on one CPU
  thread, so launch overhead would dominate.
* **Better first step (CPU) — done (2026-11-29).** Layers of at least 4096 states are
  expanded in parallel: chunks of states, contributions grouped by a hash of the
  successor state, then per-group tables merged in chunk order, bitwise independent of
  the thread count. On the M1 with 8 threads: bandwidth 10, 60 × 60 Float64 went from
  1.16 s to 0.23 s (0.79 s on one thread); BigInt from 13.3 s to 5.1 s; bandwidth 8,
  100 × 100 Float64 from 0.137 s to 0.048 s. The same grouping is the natural shape
  for a GPU version (expand, group, merge per group), if a real workload with wide
  frontiers ever needs one.
* **Rough effort.** CPU threading takes about half a day. GPU sort plus reduce-by-key
  takes 2–3 days, with sort determinism and memory sizing as the main risks.

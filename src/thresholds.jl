# Tuning constants for `method = :auto` and for multithreading.
#
# The values were calibrated on an Apple M1 (8 cores, Julia 1.13) with
# `benchmark/calibrate.jl`, which times every method on every element-type class across
# sizes and fits the constants below. To re-tune on another machine, run
#
#     julia --project=benchmark -t auto benchmark/calibrate.jl
#
# and paste the printed constants here. Relative constants change less between machines
# than the absolute speed. On an AMD Ryzen 9 5900HX (Windows, Julia 1.13.5, 2026-12-11)
# the script measured INT128_SPLIT_COST 1.1, INT128_COST 3.0, BIGINT_COST 41, and the
# multi-modular tier fitted 10.5 + 0.82·K (K = 8…168): within 1.4× of the values below
# except BIGINT_COST, which is used only beyond the prime table. On the benchmark
# matrices (benchmark/common.jl), one thread, that machine matched the M1 for Float64
# and took 1.1× as long for ComplexF64, 1.5× for 0/1 (Int128) and 1.8× for 62-bit
# entries (multi-modular). plan's rough times, about 1.4× short on the M1 itself for
# the integer kernels, run 2–3× short there; the choices, which depend only on ratios,
# are unaffected.
# Correctness never depends on them: each
# method is exact (or equally accurate) at every size, and the constants only decide
# which method is fastest.

# Cost model, in "units" of one element update or multiply in the Gray-code loop. A
# Gray method costs GRAY_SETUP_COST + steps·(GRAY_STEP_COST + m) + (multiplied steps)·m.
# The naive expansion costs NAIVE_SCAN_COST per column scanned.
const NAIVE_SCAN_COST = 13.4
const GRAY_SETUP_COST = 1000.0
const GRAY_STEP_COST = 37.0

# Relative per-unit cost of the exact integer kernels by accumulator width (Int64 = 1).
# INT128_SPLIT_COST applies when the split-word (lane) kernel is usable, i.e. rows with
# small absolute sums; INT128_COST is the plain wrapping Int128 kernel. BIGINT_COST
# (GMP, measured for entries of about 70 bits) applies only beyond the modular prime
# table, where no other exact kernel remains.
const INT128_SPLIT_COST = 1.0
const INT128_COST = 2.2
const BIGINT_COST = 75.0

# Multi-modular wide tier with K 31-bit primes (K a multiple of 4): cost per unit
# ≈ MOD_BASE_COST + MOD_LANE_COST·K. Fitted for K = 8…168 on 20×20 Glynn.
const MOD_BASE_COST = 9.0
const MOD_LANE_COST = 0.68

# Structure-aware methods (`structured.jl`). `:auto` analyses the structure only when
# the best dense method would cost more than STRUCTURE_MIN_COST units (≈ 75 µs on the
# M1), so the O(mn) analysis (≈ 10 µs at 20 × 20) adds at most ≈ 10% to a dense call. The multiset series
# costs like a Gray series plus MULTISET_DIGIT_COST per repeated column class in each
# multiplied term (its binomial weight); beyond 128 bits it runs in the multi-modular
# tier (MOD_BASE_COST + MOD_LANE_COST·K), where a step measures the same as a dense
# Gray step. The frontier DP costs FRONTIER_COST units per
# state transition (a hash-table update) plus FRONTIER_SETUP_COST per matrix entry
# (row orders, plans, tables); wider accumulators scale it by FRONTIER_INT128_COST /
# FRONTIER_BIGINT_COST. FRONTIER_COST was measured on the M1 with banded 40…100 × 40…100
# and repeated-column 24 × 24 matrices. FRONTIER_SETUP_COST was refitted after the planner
# moved to nonzero lists (`_nz_lists`): on a Windows x86-64 machine (2026-12-11), shuffled
# bands n = 40…2000, w = 1…6 fit 31.6 units per entry and 142 per transition; scaled by
# FRONTIER_COST/142 ≈ 0.70 to the M1 units.
const STRUCTURE_MIN_COST = 1.0e6

# Square Float64/ComplexF64 matrices with SMALL_GLYNN_MIN_N ≤ n ≤ SMALL_GLYNN_MAX_N
# use the single-allocation Glynn kernel `_glynn_small` (with `:auto` or `:glynn`).
# Measured on the M1, per call including setup: 16–60 ns at n = 1…4 and 0.6–1.0 µs at
# n = 7…8, against 50–100 ns and 0.65–1.0 µs through the general path (naive expansion
# at n ≤ 3, Gray-code kernel above). From n = 9 the general kernel is faster.
const SMALL_GLYNN_MIN_N = 1
const SMALL_GLYNN_MAX_N = 8

# Power-of-two equilibration of square floating-point matrices before the subset-sum
# methods (`_equilibrate`) is skipped when the column exponents, after row scaling, span
# at most this many bits. Median relative error of random 18×18 Float64 permanents, by
# the spread of column scales: 0 bits 3.6e-13, 2 bits 6.4e-13, 4 bits 2.8e-11, 8 bits
# 1.1e-5 (equilibrated: 3–9e-13 throughout).
const EQUILIBRATE_MIN_SPREAD = 2

# Most sweeps of the power-of-two Sinkhorn iteration (`_balance!`) when a matrix is
# equilibrated; it stops earlier when no exponent moves. Measured (random Gaussian
# matrices, columns scaled by 2^k, k uniform in -40:40): dense n = 8 and 14 stopped
# within 7 sweeps; with 30 % nonzeros plus the diagonal, up to 62. Matrices with scaled
# columns whose relative error exceeded 1e-8, 30 % nonzeros: n = 8, 163/300 with the
# former single sweep, 31/300 with 16 sweeps, 10/300 with 64; n = 14, 39/40, 7/40, 0/40.
# A matrix on which the iteration diverges (no total support) costs 2.5 µs at n = 8 on
# the small-matrix path (0.77 µs unscaled).
const EQUILIBRATE_SWEEPS = 64

# `logpermanent` scales the rows of a floating-point matrix (`_range_scale`) so that
# their absolute sums multiply to at most about 2^RANGE_HEADROOM_BITS: no term or
# partial sum can overflow Float64 (2^1024), even with 2^62 terms, while a permanent
# far below the row-sum bound still has about 1670 bits of range (down to 2^-1074)
# before it underflows; beyond that, `logpermanent` recomputes in BigFloat.
const RANGE_HEADROOM_BITS = 600

# Frontier layers with at least FRONTIER_PARALLEL_STATES states are expanded in
# parallel, with contributions grouped into 2^FRONTIER_BUCKETS_LOG2 hash groups. These
# two are fixed (independent of the thread count), which keeps the result identical for
# every thread count. The chunk size does not affect the result: about one wave of four
# chunks per thread, clamped to FRONTIER_CHUNK_MIN…FRONTIER_CHUNK_MAX states. Measured on
# banded 60…100 × 60…100 matrices of bandwidth 8–10.
const FRONTIER_PARALLEL_STATES = 1 << 12
const FRONTIER_BUCKETS_LOG2 = 6
const FRONTIER_CHUNK_MIN = 1 << 9
const FRONTIER_CHUNK_MAX = 1 << 12
const MULTISET_DIGIT_COST = 2.0
const FRONTIER_COST = 100.0
const FRONTIER_SETUP_COST = 22.0
const FRONTIER_INT128_COST = 1.5
const FRONTIER_BIGINT_COST = 10.0

# Tree-decomposition DP (`:treewidth`, `treewidth.jl`): TREE_COST units per unit of the
# planner's estimate (`_tree_cost_estimate`), TREE_NODE_COST per node (one per row and
# column: small tables, vectors and a hash table per pass), and a planning charge of
# TREE_SETUP_COST per matrix entry and TREE_FILL_COST·nnz²/(m+n) for the elimination
# (fill counting grows with the average degree). Wider accumulators cost as for the
# frontier DP (measured 1.3× for Int128, 7–10× for BigInt). Measured on the same Windows
# machine (one thread): shuffled bands and arrowheads n = 100…1000, random sparse
# matrices, grids and block chains give a median of 125 units per unit of the estimate
# (quartiles 83–141; random sparse matrices with three nonzeros per row are
# overestimated, 3–60) and 2000 units per node; planning 80 units per entry and 2200
# per nnz²/(m+n). All scaled by the same 0.70.
const TREE_COST = 90.0
const TREE_NODE_COST = 1400.0
const TREE_SETUP_COST = 55.0
const TREE_FILL_COST = 1500.0

# Passes of the tree DP over tables of at least TREE_PARALLEL_STATES entries run on
# threads, with the bucketed scheme (and buckets and chunk limits) of the frontier DP.
# Fixed, so the result is the same for every thread count. Measured on 16 threads:
# 2^10 gains 1.2× on a band of half-width 7 and 8× on a 90×90 random sparse matrix
# (width 23); 2^8 makes bands of half-width 5–6 30% slower (task overhead).
const TREE_PARALLEL_STATES = 1 << 10

# `:multiset_dp` (cancellation-free DP over the used-column counts per class) costs
# MULTISET_DP_COST units per state and class (measured 1.0–1.5 ns on the M1, against
# about 0.09 ns per Gray unit, on 24…40-column matrices with 4–8 classes). It stores one value per state: `:auto`
# considers it only up to MULTISET_DP_AUTO_STATES states (32 MiB of Float64), and an
# explicit `method = :multiset_dp` is refused beyond MULTISET_DP_MAX_STATES.
const MULTISET_DP_COST = 11.0
const MULTISET_DP_AUTO_STATES = 1 << 22
const MULTISET_DP_MAX_STATES = 1 << 28

# With an accelerator backend, connected components with at most BACKEND_CPU_MAX_N
# columns are computed on the CPU: their 2^(n-1) ≤ 2^15 terms take well under a
# millisecond there, less than one device launch.
const BACKEND_CPU_MAX_N = 16

# Gray-code series are split into ≥ 2^MIN_BLOCK_BITS-term blocks, at most
# 2^MAX_BLOCKS_LOG2 blocks. A series shorter than 2^(MIN_BLOCK_BITS+1) terms runs in a
# single block on the calling thread. On the M1 the measured crossover sits between 12
# and 13 depending on the run, so the conservative value is used.
const MIN_BLOCK_BITS = 13

# permanent_estimate: samples per block (one random stream per block; the layout depends
# only on the number of samples, so results do not depend on the thread count), and the
# most squarings in the upper bound on ‖A‖₂ (cost O(n³) each).
const ESTIMATE_BLOCK = 4096
const ESTIMATE_NORM_SQUARINGS = 12
const MAX_BLOCKS_LOG2 = 9

# Largest Gray-code length (in bits) the dense exponential methods accept.
const MAX_GRAY_BITS = 62

# permanent_estimate(method = :walk): Mann's walk estimator (arXiv:2611.33485). A matrix
# is μ-permutationally dominant when μ Σ_{v≠π(u)} |a_uv| ≤ |a_u,π(u)| for every row u.
# The estimator needs μ > 1; its expected walk length is μ/(μ - 1), and its second
# moment is at most n²(μ² + 1)/(4(μ² - 1)²) (Lemma 4), both of which grow without bound
# as μ → 1, so μ below WALK_MU_MIN is refused unless the caller lowers `mumin`. (The
# sample count for a relative error follows from Lemma 4 and Chebyshev; see walk.jl.)
const WALK_MU_MIN = 1.25

# permanent_estimate(method = :auto) computes a block exactly when the cost `plan`
# estimates for it is at most this many units (about 0.75 s on one M1 core).
const ESTIMATE_MAX_WORK = 1.0e10

# permanent_estimate(method = :sis): Elbek et al. (arXiv:2608.15390) run the
# Dulmage–Mendelsohn filter when the chosen pair's scaled entry is below 0.33 (their
# θ_th, "not fine tuned"); trajectories per random stream; and the default number of
# trajectories (each costs O(n + nnz) and more when filtering runs).
const SIS_DM_THRESHOLD = 0.33
const SIS_BLOCK = 256
const SIS_DEFAULT_SAMPLES = 10_000

# hafnian, loop_hafnian: subsets of the pairing per block (one task each; the blocks
# are summed in order, so the result does not depend on the thread count).
const HAFNIAN_BLOCK = 64

# permanent_bounds: leakage thresholds λ tried for the Narang–Perkins 2 × 2 block
# correction of the Bethe lower bound (every λ gives a valid bound; the best is kept).
const NP_LEAKAGES = (0.05, 0.1, 0.25, 0.5, Inf)

# permanent_estimate(method = :sis, proposal = :bp): Chen & Liu's defaults (arXiv:
# 2612.17129, eq. (1), Algorithm 2 and Appendix B.1): defensive mixture weight, relative
# message change that propagates a repair, message clipping, root tolerance. Except the
# mixture weight, theirs being 0.005: a permutation that the messages exclude by mistake is
# drawn through it alone, with a weight up to 1/0.005 larger at each such step.
const SIS_BP_DEFENSIVE = 0.05
const SIS_BP_TAU = 0.05
const SIS_BP_CLIP_LO = exp(-35.0)
const SIS_BP_CLIP_HI = exp(35.0)
const SIS_BP_ROOT_TOL = 1e-5
# Rows left when the trajectory finishes the residual exactly (2^K K work).
const SIS_BP_TAIL = 12

# permanent_estimate(method = :auto) on sparse input: a fully indecomposable block of at
# most this many rows is made dense for the cost model and, if cheap enough, an exact
# value (2048² Float64 entries: 32 MiB); a larger block is only estimated.
const SPARSE_PLAN_MAX = 2048

# A non-negative floating-point matrix is balanced (`_balance`) before the subset-sum
# methods when its nonzero entries differ by more than BALANCE_MIN_RATIO, two sweeps leave it
# far from doubly stochastic (`_near_doubly_stochastic`), and the scale factors found, as
# powers of two, spread over at least BALANCE_MIN_SPREAD exponents. The iteration only has to
# be right to the nearest power of two, so its tolerance is loose; stopping at the limit
# costs accuracy only. Largest error of log per(I + λA), 8 × 8, 40 % nonzeros, 60 matrices,
# without balancing: 1.4e-10 at λ = 1e3, 2.3e-5 at 1e6; with it, below 1e-13.
const BALANCE_MIN_RATIO = 32
const BALANCE_MIN_SPREAD = 3
const BALANCE_TOL = 1e-2
const BALANCE_MAXITER = 2_000

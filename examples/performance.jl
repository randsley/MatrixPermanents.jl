# # Performance
#
# This tutorial covers what determines how long `permanent` takes, how to use threads,
# why the results do not depend on the number of threads, and how to compute many small
# permanents quickly. The structure-aware methods, which are by far the largest speed-up
# when they apply, have their own tutorial (Structure and `:auto`).

using MatrixPermanents, Random, Printf
rng = Xoshiro(5);

# ## Timing correctly
#
# Julia compiles a method the first time it is called with new argument types, so the
# first call is slower:

A = randn(rng, 18, 18)
first_call = @elapsed permanent(A)
second_call = @elapsed permanent(A)
@printf("first call %.3f s, second call %.4f s\n", first_call, second_call)

# Time the second and later calls, and take the minimum of several runs (or use
# BenchmarkTools.jl, whose `@btime` does this). The helper used below:

function seconds(f; runs = 3)
    f()
    return minimum(@elapsed(f()) for _ in 1:runs)
end;

# ## How the time grows
#
# A dense ``n×n`` permanent sums ``2^{n-1}`` terms, each updated in ``O(n)`` operations,
# so each extra row roughly doubles the time. On one thread:

for n in 14:2:22
    B = randn(rng, n, n)
    @printf("n = %d   %.2e s\n", n, seconds(() -> permanent(B; threads = false)))
end

# Complex matrices take about three times as long as real ones (a complex multiply is
# four real multiplies), and exact integers depend on the size of the result, as the next
# section shows. [`MatrixPermanents.plan`](@ref) gives a rough time before you start.

# ## Exact integers: the result's size sets the cost
#
# For integer matrices `permanent` picks the narrowest arithmetic in which the result
# is certain to fit (see the exact-arithmetic tutorial): wrapping `Int64`, wrapping
# `Int128`, or several primes in parallel (multi-modular) beyond 128 bits. Each step
# costs more per term. Entries between ``-9`` and ``9`` cross the 128-bit line between
# ``n = 22`` and ``n = 23``:

for n in (20, 22, 23, 24)
    Z = rand(rng, -9:9, n, n)
    @printf("n = %d   %-26s rough time %.2g s\n", n, MatrixPermanents.plan(BigInt, Z).arithmetic,
            MatrixPermanents.plan(BigInt, Z).cost * 7.5e-11)
end

# The rough times assume an Apple M1, on which the cost model was calibrated; the
# laptop described below takes 2 to 3 times as long as they say for exact integers. Measured
# there, the step from `Int128` to multi-modular arithmetic costs about ten times per
# term: 0.058 s for ``n = 22``, 1.2 s for ``n = 23``. If an approximate value is enough, `permanent(Float64, Z)` avoids it.

# ## Threads
#
# Start Julia with several threads (`julia -t auto`, or set `JULIA_NUM_THREADS`).
# `permanent` then splits the sum into blocks and adds them on all threads; nothing
# needs to change in the call. This page was built with

Threads.nthreads()

# threads. Measured on a laptop with an AMD Ryzen 9 5900HX (8 cores, 16 threads) on
# 2026-12-11, seconds with one thread and with 16:
#
# | ``n`` | `Float64` | `ComplexF64` | exact, entries in ``-9:9`` |
# |:--|:--|:--|:--|
# | 20 | 0.0026 → 0.00042 | 0.0075 → 0.00096 | 0.013 → 0.0019 |
# | 22 | 0.015 → 0.0021 | 0.036 → 0.0044 | 0.055 → 0.0071 |
# | 24 | 0.044 → 0.0059 | 0.14 → 0.017 | 2.6 → 0.33 |
# | 26 | 0.24 → 0.031 | 0.65 → 0.094 | 11 → 1.6 |
# | 28 | 0.79 → 0.11 | 2.6 → 0.33 | – → 6.4 |
#
# That is a speed-up of 6 to 8 on 8 cores. The structure-aware methods use threads for
# their large layers too, with smaller gains (1.5 to 3 here: a ``2000×2000`` band in
# 3.4 → 1.0 s, a sparse ``90×90`` matrix with `:treewidth` in 0.053 → 0.025 s).
#
# `threads = false` runs a call on one thread, whatever Julia was started with.

# ## Results do not depend on the thread count
#
# The blocks are laid out by the matrix size alone, and their sums are added in a fixed
# order. The result is therefore the same, bit for bit, with one thread or many, and on
# machines with different numbers of cores:

A = randn(rng, 24, 24)
permanent(A; threads = false) === permanent(A)

# The same holds for the structure-aware methods. Reproducible floating-point results
# make tests and comparisons between runs straightforward: no tolerance is needed to
# compare a result with one computed earlier on another machine, as long as the Julia
# version and the processor architecture are the same.

# ## Many small permanents
#
# Boson sampling, likelihood computations and Monte Carlo methods often need very many
# permanents of small matrices. For square `Float64` and `ComplexF64` matrices up to
# ``8×8``, `permanent` uses a kernel with a single small allocation, so a call costs
# from tens of nanoseconds to a microsecond or two:

for n in (2, 4, 6, 8)
    B = randn(rng, ComplexF64, n, n)
    t = seconds(() -> for _ in 1:10_000; permanent(B); end) / 10_000
    @printf("n = %d   %.0f ns per call\n", n, 1e9 * t)
end

# Small permanents are not split across threads (it would not pay), so to use all
# threads, parallelise the loop over the matrices and pass `threads = false`:

matrices = [randn(rng, ComplexF64, 6, 6) for _ in 1:100_000]

function all_permanents(matrices)
    out = Vector{ComplexF64}(undef, length(matrices))
    Threads.@threads for i in eachindex(matrices)
        out[i] = permanent(matrices[i]; threads = false)
    end
    return out
end

serial = [permanent(M) for M in matrices]
all_permanents(matrices) == serial

# With 16 threads on the machine above, the threaded loop took 0.0069 s against
# 0.042 s for the plain loop. `threads = false` matters for medium sizes: a permanent of
# ``16×16`` or larger is split across threads by default, and nested parallelism only
# adds overhead.

# ## Too large for `permanent`: estimates
#
# A dense ``60×60`` permanent is far out of reach:

E = randn(rng, 60, 60) ./ sqrt(60)
@printf("rough time: %.0f years\n", MatrixPermanents.plan(E).cost * 7.5e-11 / 3.15e7)

# [`permanent_estimate`](@ref) averages random samples of Glynn's formula (Gurvits'
# estimator) and reports the sample standard error and a bound that holds with
# probability `conf` (0.99 by default) for every matrix. Its error is *additive*: it
# scales with ``\|A\|_2^n / \sqrt{N}``, not with the permanent. It works well when the
# permanent is not much smaller than ``\|A\|_2^n``, for example near the identity.
# Checked first where the exact value is available:

P24 = [i == j ? 1.0 : 0.0 for i in 1:24, j in 1:24] .+ 0.2 .* randn(rng, 24, 24) ./ sqrt(24)
r = permanent_estimate(P24; nsamples = 10^6, seed = 1)
@printf("exact %.5f, estimate %.5f ± %.5f\n", permanent(P24), r.estimate, r.stderr)

# and then at ``n = 60``, in a fraction of a second:

P60 = [i == j ? 1.0 : 0.0 for i in 1:60, j in 1:60] .+ 0.2 .* randn(rng, 60, 60) ./ sqrt(60)
r = permanent_estimate(P60; nsamples = 10^6, seed = 1)
@printf("estimate %.4f ± %.4f (%.1f %%)\n", r.estimate, r.stderr, 100 * r.stderr / abs(r.estimate))

# For a random Gaussian matrix the permanent is exponentially smaller than
# ``\|A\|_2^n``, and the standard error is larger than the value itself:

G = randn(rng, 20, 20) ./ sqrt(20)
r = permanent_estimate(G; nsamples = 10^6, seed = 1)
@printf("exact %.2e, estimate %.2e ± %.2e\n", permanent(G), r.estimate, r.stderr)

# More samples do not rescue this: the error falls only as ``1/\sqrt{N}``. The
# guaranteed `bound` (here, `r.bound`) is looser still than the standard error; it
# holds without assumptions, while the standard error is the typical size of the
# error. Results depend only on the matrix, `nsamples` and `seed`, on any number of
# threads.
#
# ## Summary
#
# * Measure the second call, not the first; `MatrixPermanents.plan` estimates in
#   advance.
# * Dense permanents double in time with each row; complex ones cost about three times
#   real ones; exact results beyond 128 bits cost about ten times more per term.
# * Start Julia with threads; results are bitwise the same with any number of them.
# * For many small matrices, thread the outer loop and pass `threads = false`.
# * For large matrices with structure, the structure-aware methods matter far more
#   than threads; for very large dense exact permanents, see the GPU tutorial.
# * Beyond exact methods, `permanent_estimate` gives an estimate with error bars; it is
#   useful when the permanent is not much smaller than ``\|A\|_2^n``.

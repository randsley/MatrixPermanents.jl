# Calibrate the constants in src/thresholds.jl on the current machine.
#
#     julia --project=benchmark -t auto benchmark/calibrate.jl
#
# Prints measured per-unit costs and the constants to paste into src/thresholds.jl.
# A "unit" is one element update plus one multiply in the Gray-code loop. A Glynn
# evaluation of an n×n matrix costs 2^(n-1)·2n units.

using MatrixPermanents, BenchmarkTools, Random, Printf
const MP = MatrixPermanents

Random.seed!(1)
mintime(f) = minimum(@benchmark($f(), samples = 5, evals = 1, seconds = 20)).time / 1e9

println("Machine: ", Sys.cpu_info()[1].model, ", ", Sys.CPU_THREADS, " logical cores, Julia ", VERSION,
        ", threads = ", Threads.nthreads())

# --- per-unit cost of each kernel (single thread, square Glynn, 2^(n-1)·2n units) ----
n = 20
units = exp2(n - 1) * 2n
function kernel_time(A)
    D, v0, w, nb = MP._glynn_parts(A)
    return mintime(() -> MP._gray_sum(D, v0, w, nb, false))
end
A01 = rand(0:1, n, n)
t_f64 = kernel_time(randn(n, n))
t_c64 = kernel_time(randn(ComplexF64, n, n))
t_i64 = kernel_time(Int64.(A01))
t_i128 = kernel_time(Int128.(A01))
D, v0, w, nb = MP._glynn_parts(Int128.(A01))
Ds, v0s = MP._split_parts(D, v0, MP._lane_layout(A01))
t_split = mintime(() -> MP._gray_sum(Ds, v0s, w, nb, false))
nb_big = 14
Abig = rand(big(2)^69:big(2)^70, nb_big, nb_big)
D, v0, w, nbb = MP._glynn_parts(Abig)
t_big = mintime(() -> MP._gray_sum(D, v0, w, nbb, false)) / (exp2(nb_big - 1) * 2nb_big) * units

for (lbl, t) in (("Float64", t_f64), ("ComplexF64", t_c64), ("Int64", t_i64),
                 ("Int128 split-word", t_split), ("Int128 plain", t_i128), ("BigInt (70-bit entries)", t_big))
    @printf("  %-24s %8.3f ns/unit   (%.2f× Int64)\n", lbl, 1e9 * t / units, t / t_i64)
end

# --- cost-model constants, from whole calls through the public API ------------------
# Model (units of the element type's Gray-loop cost):
#   naive  ≈ NAIVE_SCAN_COST · n Σ_{i<m} n!/(n-i)!
#   Gray   ≈ GRAY_SETUP_COST + steps·(GRAY_STEP_COST + m) + multiplied_steps·m
# Square naive for n = 3..6 (the naive/Gray crossover region) gives the scan cost. Tiny square Glynn (n = 2..4) gives the
# setup. Thin rectangular Ryser (3 × 10..14), where per-step overhead dominates, gives
# the step cost.
function small_costs(T)
    unit = (T === Float64 ? t_f64 : t_i64) / units
    gen(r, c) = T <: Integer ? T.(rand(1:3, r, c)) : randn(T, r, c)
    tcall(A, meth) = mintime(() -> permanent(A; method = meth, threads = false)) / unit
    scan = [tcall(gen(k, k), :naive) / MP._naive_scans(k, k) for k in 3:6]
    setup = [tcall(gen(k, k), :glynn) - exp2(k - 1) * 2k for k in 2:4]
    S = sum(setup) / length(setup)
    step = Float64[]
    for c in 10:14
        prods = sum(MP._binomial_float(c, i) for i in 0:3)
        push!(step, (tcall(gen(3, c), :ryser) - S - 3prods) / exp2(c) - 3)
    end
    return sum(scan) / length(scan), S, sum(step) / length(step)
end
scan_f, setup_f, step_f = small_costs(Float64)
scan_i, setup_i, step_i = small_costs(Int64)
@printf("  naive scan cost:  %6.1f units (Float64), %6.1f units (Int64)\n", scan_f, scan_i)
@printf("  Gray setup cost:  %6.0f units (Float64), %6.0f units (Int64)\n", setup_f, setup_i)
@printf("  Gray step cost:   %6.1f units (Float64), %6.1f units (Int64)\n", step_f, step_i)

# --- threading: smallest profitable block size ----------------------------------------
# Re-implements the block driver with an explicit block size 2^b and finds the smallest
# b for which a two-block threaded split beats a single block. Then a series of
# 2^(b+1) terms profits from threads, and that b is MIN_BLOCK_BITS.
function blocked_sum(D, v0, w, nbits, b)
    nblk = 1 << max(nbits - b, 0)
    len = (1 << nbits) ÷ nblk
    partial = Vector{eltype(v0)}(undef, nblk)
    tasks = [Threads.@spawn(for i in t:Threads.nthreads():nblk
                 partial[i] = MP._gray_block_sum(D, v0, w, (i - 1) * len, i * len)
             end) for t in 1:min(Threads.nthreads(), nblk)]
    foreach(wait, tasks)
    return sum(partial)
end
function block_crossover()
    Threads.nthreads() > 1 || return MP.MIN_BLOCK_BITS
    println("  speed-up of a 2-block threaded split over one block (Float64 Glynn):")
    for b in 6:16
        k = b + 2                                 # 2^(k-1) = 2^(b+1) terms
        D, v0, w, nbk = MP._glynn_parts(randn(k, k))
        t1 = mintime(() -> MP._gray_block_sum(D, v0, w, 0, 1 << nbk))
        t2 = mintime(() -> blocked_sum(D, v0, w, nbk, b))
        @printf("    block 2^%-2d: %.2f×\n", b, t1 / t2)
        t1 / t2 > 1.3 && return b
    end
    return MP.MIN_BLOCK_BITS
end
min_block_bits = block_crossover()

println("\n# Paste into src/thresholds.jl:")
# Float64 and Int64 constants are averaged geometrically: they differ by less than 2×.
@printf("const NAIVE_SCAN_COST = %.1f\n", sqrt(scan_f * scan_i))
@printf("const GRAY_SETUP_COST = %.0f\n", sqrt(setup_f * setup_i))
@printf("const GRAY_STEP_COST = %.1f\n", max(step_f, step_i))   # the larger: mispicking thin Gray is costlier
@printf("const INT128_SPLIT_COST = %.1f\n", t_split / t_i64)
@printf("const INT128_COST = %.1f\n", t_i128 / t_i64)
@printf("const BIGINT_COST = %.0f\n", t_big / t_i64)
println("const MIN_BLOCK_BITS = ", min_block_bits,
        Threads.nthreads() > 1 ? "" : "   # unchanged: run with -t auto to calibrate")

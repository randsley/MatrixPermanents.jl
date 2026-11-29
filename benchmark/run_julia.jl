# Julia benchmarks: MatrixPermanents.jl (1 thread and all threads) against Permanents.jl
# (ryser, fast_glynn_perm; single-threaded).
#
#     julia --project=benchmark -t auto benchmark/run_julia.jl
#
# Environment: BENCH_NS (default "16:2:28"), BENCH_MAX_SECONDS (default 120).
# Writes benchmark/results/julia.csv and benchmark/results/machine_julia.toml.

using MatrixPermanents, Permanents
using Pkg

include("common.jl")

const RESULTS = joinpath(@__DIR__, "results")
mkpath(RESULTS)

info = machine_info()
info["MatrixPermanents"] = string(pkgversion(MatrixPermanents))
info["Permanents"] = string(pkgversion(Permanents))
write_info(joinpath(RESULTS, "machine_julia.toml"), info)
println("Machine: ", info)

io = open_csv(joinpath(RESULTS, "julia.csv"))
nthreads = Threads.nthreads()

# Exact (or high-precision) references: MatrixPermanents is exact for the integer kinds;
# for floats the reference is the Float64 result of MatrixPermanents itself, so `relerr`
# measures agreement between implementations (accuracy against BigFloat is in the docs).
reference(kind, A) = kind in ("Int01", "BigInt") ? permanent(BigInt, A) : permanent(A)

# MatrixPermanents returns the input's integer type and throws OverflowError when the
# exact permanent does not fit. For 0/1 `Int` input beyond n ≈ 25 the exact result needs
# more than 64 bits, so the integer kinds are called as `permanent(BigInt, A)`. The
# internal accumulator is still chosen by the magnitude bound (wrapping Int128 here),
# and the conversion of A costs O(n²).
mp(A; threads) = eltype(A) <: Integer ? permanent(BigInt, A; threads) : permanent(A; threads)

impls = [
    ("MatrixPermanents", "permanent", 1, A -> mp(A; threads = false)),
    ("MatrixPermanents", "permanent", nthreads, A -> mp(A; threads = true)),
    ("Permanents.jl", "ryser", 1, A -> Permanents.ryser(A)),
    ("Permanents.jl", "fast_glynn_perm", 1, A -> Permanents.fast_glynn_perm(A)),
]
nthreads == 1 && deleteat!(impls, 2)

for kind in bench_kinds()
    println("\n== $kind ==")
    warm = test_matrix(kind, 6)
    for (_, _, _, f) in impls
        try
            f(warm)
        catch
        end
    end
    last = Dict{Int, Tuple{Float64, Int}}()          # impl index => (time, n)
    for n in bench_ns()
        A = test_matrix(kind, n)
        ref = reference(kind, A)
        for (k, (impl, fn, th, f)) in enumerate(impls)
            pred = haskey(last, k) ? predict(last[k][1], last[k][2], n) : 0.0
            t = run_case(io, impl, fn, kind, n, th, () -> f(A), ref, pred)
            isfinite(t) && (last[k] = (t, n))   # errors are cheap: retry at larger n
        end
    end
end
close(io)
println("\nwrote ", joinpath(RESULTS, "julia.csv"))

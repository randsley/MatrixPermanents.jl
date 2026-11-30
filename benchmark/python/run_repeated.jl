# Repeated rows: MatrixPermanents' `:multiset` series (and `:auto`, which should choose
# it) against piquasso's permanent with row multiplicities (BB/FG over an n-ary Gray
# code; Morse et al. 2024, arXiv:2309.07027 eq. 8), and against dense Glynn.
#
#     julia --project=benchmark/python -t auto benchmark/python/run_repeated.jl
#
# Inputs: complex Gaussian n×n matrices whose rows take t distinct values, each repeated
# μ = n/t times (rows grouped, columns generic). Two series:
#
# * "rows8": t = 8 distinct rows, μ = n/8, n = 16:8:64;
# * "mu2":   every row twice (μ = 2, t = n/2), n = 16:4:44.
#
# MatrixPermanents is given the full n×n matrix and finds the repetitions itself (that
# detection is inside its timing); piquasso is given the t×n matrix of distinct rows and
# the multiplicities, built outside the timing. "piquasso (unit multiplicities)" passes
# the full matrix with all multiplicities 1, i.e. piquasso's dense algorithm.
# The reference is MatrixPermanents' Float64 `:multiset` result.
#
# Environment: BENCH_MAX_SECONDS (default 120), REPEATED_SERIES (default "rows8,mu2").
# Writes benchmark/results/repeated.csv (the eltype column holds the series name) and
# benchmark/results/machine_repeated.toml.

using PythonCall, MatrixPermanents, Random

include(joinpath(@__DIR__, "..", "common.jl"))

const RESULTS = joinpath(@__DIR__, "..", "results")
mkpath(RESULTS)

np = pyimport("numpy")
pqp = pyimport("piquasso._math.permanent")

info = machine_info()
info["MatrixPermanents"] = string(pkgversion(MatrixPermanents))
info["piquasso"] = pyconvert(String, pyimport("importlib.metadata").version("piquasso"))
write_info(joinpath(RESULTS, "machine_repeated.toml"), info)
println("Machine: ", info)

const SERIES = Dict("rows8" => (16:8:64, n -> 8), "mu2" => (16:4:44, n -> n ÷ 2))
series_names() = String.(split(get(ENV, "REPEATED_SERIES", "rows8,mu2"), ','))

# Distinct rows R (t×n) and the full matrix A with each row repeated μ times.
function repeated_matrix(name, n)
    t = SERIES[name][2](n)
    μ = n ÷ t
    R = randn(Xoshiro(104729 * n + length(name)), ComplexF64, t, n) ./ sqrt(n)
    return R, fill(μ, t), R[repeat(1:t, inner = μ), :]
end

# Work estimates for the time-budget predictor (terms × n).
multiset_work(μ, n) = prod(m -> m + 1.0, μ) * n
dense_work(μ, n) = 2.0^(n - 1) * n

nth = Threads.nthreads()
# (impl, function, threads, work, prepare(R, μ, A), call(prepared))
impls = [
    ("MatrixPermanents", ":multiset", 1, multiset_work, (R, μ, A) -> A,
     A -> permanent(A; method = :multiset, threads = false)),
    ("MatrixPermanents", ":multiset", nth, multiset_work, (R, μ, A) -> A,
     A -> permanent(A; method = :multiset, threads = true)),
    ("MatrixPermanents", ":auto", nth, multiset_work, (R, μ, A) -> A,
     A -> permanent(A; threads = true)),
    ("MatrixPermanents", ":glynn (dense)", nth, dense_work, (R, μ, A) -> A,
     A -> permanent(A; method = :glynn, threads = true)),
    ("piquasso", "permanent (multiplicities)", 1, multiset_work,
     (R, μ, A) -> (np.ascontiguousarray(np.asarray(R; dtype = np.complex128)),
                   np.asarray(μ; dtype = np.int32), np.ones(size(R, 2); dtype = np.int32)),
     ((a, r, c),) -> pqp.permanent(a, r, c).item()),
    ("piquasso", "permanent (unit multiplicities)", 1, dense_work,
     (R, μ, A) -> (np.ascontiguousarray(np.asarray(A; dtype = np.complex128)),
                   np.ones(size(A, 1); dtype = np.int32), np.ones(size(A, 2); dtype = np.int32)),
     ((a, r, c),) -> pqp.permanent(a, r, c).item()),
]
nth == 1 && deleteat!(impls, 2)

tojulia(r) = pyconvert(ComplexF64, r)

let (R, μ, A) = repeated_matrix("rows8", 16)          # compilation, first calls
    foreach(im -> im[6](im[5](R, μ, A)), impls)
end

io = open(joinpath(RESULTS, "repeated.csv"), "w")
println(io, CSV_HEADER)
for name in series_names()
    println("\n== $name ==")
    last = Dict{Int, Tuple{Float64, Float64}}()        # impl => (time, work)
    for n in SERIES[name][1]
        R, μ, A = repeated_matrix(name, n)
        ref = permanent(A; method = :multiset)
        for (k, (impl, fn, th, work, prep, call)) in enumerate(impls)
            w = work(μ, n)
            pred = haskey(last, k) ? last[k][1] * w / last[k][2] : 0.0
            a = prep(R, μ, A)
            t = run_case(io, impl, fn, name, n, th, () -> tojulia(call(a)), ref, pred)
            isfinite(t) && (last[k] = (t, w))
        end
    end
end
close(io)
println("\nwrote ", joinpath(RESULTS, "repeated.csv"))

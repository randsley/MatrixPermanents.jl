# Python baselines through PythonCall/CondaPkg: thewalrus.perm (numba; methods "bbfg"
# and "ryser") and qc-permanent (C++; permanent.opt / glynn / ryser). Both are
# single-threaded. Inputs are the same seeded matrices as run_julia.jl, converted to
# C-contiguous numpy arrays once, outside the timed region.
#
#     julia --project=benchmark/python benchmark/python/run_python.jl
#
# Environment: BENCH_NS (default "16:2:28"), BENCH_MAX_SECONDS (default 120).
# Writes benchmark/results/python.csv and benchmark/results/machine_python.toml.

using PythonCall, MatrixPermanents

include(joinpath(@__DIR__, "..", "common.jl"))

const RESULTS = joinpath(@__DIR__, "..", "results")
mkpath(RESULTS)

np = pyimport("numpy")
tw = pyimport("thewalrus")
pm = pyimport("permanent")
sys = pyimport("sys")

info = machine_info()
info["python"] = pyconvert(String, sys.version)
info["numpy"] = pyconvert(String, np.__version__)
info["thewalrus"] = pyconvert(String, tw.__version__)
info["qc-permanent"] = pyconvert(String, pm.__version__)
info["numba"] = pyconvert(String, pyimport("numba").__version__)
write_info(joinpath(RESULTS, "machine_python.toml"), info)
println("Machine: ", info)

tonp(A) = np.ascontiguousarray(np.asarray(A))

impls = [
    ("thewalrus", "perm(bbfg)", a -> tw.perm(a; method = "bbfg")),
    ("thewalrus", "perm(ryser)", a -> tw.perm(a; method = "ryser")),
    ("qc-permanent", "opt", a -> pm.opt(a)),
    ("qc-permanent", "glynn", a -> pm.glynn(a)),
    ("qc-permanent", "ryser", a -> pm.ryser(a)),
]

# Python scalars → Julia numbers (int64 results come back as Python ints).
tojulia(r) = pyconvert(Number, r)

io = open_csv(joinpath(RESULTS, "python.csv"))
for kind in bench_kinds()
    println("\n== $kind ==")
    if kind == "BigInt"
        # numpy has no arbitrary-precision dtype that numba or the C++ kernels accept.
        for (impl, fn, _) in impls, n in bench_ns()
            write_row(io, impl, fn, kind, n, 1, nothing, "unsupported", NaN)
        end
        continue
    end
    warm = tonp(test_matrix(kind, 6))
    foreach(((_, _, f),) -> f(warm), impls)        # numba JIT compilation
    last = Dict{Int, Tuple{Float64, Int}}()
    for n in bench_ns()
        A = test_matrix(kind, n)
        a = tonp(A)
        ref = kind == "Int01" ? permanent(BigInt, A) : permanent(A)
        for (k, (impl, fn, f)) in enumerate(impls)
            pred = haskey(last, k) ? predict(last[k][1], last[k][2], n) : 0.0
            t = run_case(io, impl, fn, kind, n, 1, () -> tojulia(f(a)), ref, pred)
            isfinite(t) && (last[k] = (t, n))
        end
    end
end
close(io)
println("\nwrote ", joinpath(RESULTS, "python.csv"))

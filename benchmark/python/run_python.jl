# Python baselines through PythonCall/CondaPkg:
#
# * thewalrus.perm (numba; methods "bbfg" and "ryser"), single-threaded;
# * qc-permanent (C++; permanent.opt / glynn / ryser), single-threaded;
# * exqalibur (Quandela, the C++ backend of Perceval): permanent_fl / permanent_cx /
#   permanent_in with its default algorithm choice (Glynn on 1–2 threads, Ryser
#   otherwise), on 1 thread and on EXQALIBUR_THREADS threads (default
#   Sys.CPU_THREADS) via exqalibur.Config.compute_max_thread_count. permanent_in
#   computes in int64 and wraps on overflow;
# * piquasso (C++ BB/FG with row/column multiplicities, arXiv:2309.07027 eq. 8),
#   single-threaded, complex128 arithmetic (real and 0/1 inputs are passed as complex;
#   the result is a 0-d array, read with .item());
# * SymPy Matrix.per() (exact, pure Python), for the integer kinds.
#
# Inputs are the same seeded matrices as run_julia.jl, converted once, outside the
# timed region (numpy arrays; nested lists of Python ints for SymPy).
#
#     julia --project=benchmark/python -t 1 benchmark/python/run_python.jl
#     PY_SUITE=piquasso julia --project=benchmark/python -t 1 benchmark/python/run_python.jl
#
# piquasso runs in a process of its own (PY_SUITE=piquasso): once it is imported, numba
# can no longer compile new functions in that interpreter ("LLVM ERROR: Symbol not
# found: ...piquasso..._math7hafnian..."), which breaks thewalrus.
#
# Environment: PY_SUITE ("main", the default, or "piquasso"), BENCH_NS (default
# "16:2:28"), BENCH_MAX_SECONDS (default 120), BENCH_KINDS, EXQALIBUR_THREADS.
# Writes benchmark/results/python.csv and machine_python.toml (main), or
# python_piquasso.csv and machine_python_piquasso.toml (piquasso).

using PythonCall, MatrixPermanents

include(joinpath(@__DIR__, "..", "common.jl"))

const RESULTS = joinpath(@__DIR__, "..", "results")
mkpath(RESULTS)
const NTHREADS = parse(Int, get(ENV, "EXQALIBUR_THREADS", string(Sys.CPU_THREADS)))
const SUITE = get(ENV, "PY_SUITE", "main")
SUITE in ("main", "piquasso") || error("PY_SUITE must be \"main\" or \"piquasso\"")
const MAIN = SUITE == "main"
const SUFFIX = MAIN ? "" : "_piquasso"

np = pyimport("numpy")
sys = pyimport("sys")
version(pkg) = pyconvert(String, pyimport("importlib.metadata").version(pkg))

info = machine_info()
info["python"] = pyconvert(String, sys.version)
info["numpy"] = pyconvert(String, np.__version__)
if MAIN
    tw = pyimport("thewalrus")
    pm = pyimport("permanent")
    xq = pyimport("exqalibur")
    sp = pyimport("sympy")
    info["thewalrus"] = pyconvert(String, tw.__version__)
    info["qc-permanent"] = pyconvert(String, pm.__version__)
    info["numba"] = pyconvert(String, pyimport("numba").__version__)
    info["exqalibur"] = version("exqalibur")
    info["exqalibur_threads"] = string(NTHREADS)
    info["sympy"] = pyconvert(String, sp.__version__)
else
    pqp = pyimport("piquasso._math.permanent")
    info["piquasso"] = version("piquasso")
end
write_info(joinpath(RESULTS, "machine_python$SUFFIX.toml"), info)
println("Machine: ", info)

tonp(A) = np.ascontiguousarray(np.asarray(A))
tonp(A, dtype) = np.ascontiguousarray(np.asarray(A; dtype = dtype))
pyints(A) = pylist([pylist([Py(A[i, j]) for j in axes(A, 2)]) for i in axes(A, 1)])

const NUMERIC = ("Float64", "ComplexF64", "Int01")

# exqalibur's entry point and dtype by kind.
# permanent_in refuses Glynn ("Cannot use Glynn for int"), which is exqalibur's own
# default on 1–2 threads, so integers use ptype = "ryser"; floats keep the default ("").
exq_prepare(kind, A) = kind == "Float64" ? (xq.permanent_fl, tonp(A, np.float64), "") :
                       kind == "ComplexF64" ? (xq.permanent_cx, tonp(A, np.complex128), "") :
                       (xq.permanent_in, tonp(A, np.int64), "ryser")
function exq_call(T)
    return ((f, a, ptype),) -> begin
        xq.Config.compute_max_thread_count = T
        f(a; ptype = ptype)
    end
end

# piquasso: complex128 matrix plus unit row/column multiplicities.
pq_prepare(kind, A) = (tonp(A, np.complex128), np.ones(size(A, 1); dtype = np.int32),
                       np.ones(size(A, 2); dtype = np.int32))

# (impl, function, threads, kinds, prepare(kind, A), call(prepared))
impls = MAIN ? [
    ("thewalrus", "perm(bbfg)", 1, NUMERIC, (k, A) -> tonp(A), a -> tw.perm(a; method = "bbfg")),
    ("thewalrus", "perm(ryser)", 1, NUMERIC, (k, A) -> tonp(A), a -> tw.perm(a; method = "ryser")),
    ("qc-permanent", "opt", 1, NUMERIC, (k, A) -> tonp(A), a -> pm.opt(a)),
    ("qc-permanent", "glynn", 1, NUMERIC, (k, A) -> tonp(A), a -> pm.glynn(a)),
    ("qc-permanent", "ryser", 1, NUMERIC, (k, A) -> tonp(A), a -> pm.ryser(a)),
    ("exqalibur", "permanent", 1, NUMERIC, exq_prepare, exq_call(1)),
    ("exqalibur", "permanent", NTHREADS, NUMERIC, exq_prepare, exq_call(NTHREADS)),
    ("sympy", "Matrix.per", 1, ("Int01", "BigInt"), (k, A) -> sp.Matrix(pyints(A)), M -> pybuiltins.int(M.per())),
] : [
    ("piquasso", "permanent", 1, NUMERIC, pq_prepare, ((a, r, c),) -> pqp.permanent(a, r, c).item()),
]

# Python scalars → Julia numbers (Python ints of any size come back as Integer or
# BigInt). Real kinds take the real part of a complex result (piquasso).
tojulia(kind, r) = (x = pyconvert(Number, r); kind == "Float64" ? real(x) : x)

io = open_csv(joinpath(RESULTS, "python$SUFFIX.csv"))
for kind in bench_kinds()
    println("\n== $kind ==")
    active = [k for (k, im) in enumerate(impls) if kind in im[4]]
    for (k, (impl, fn, th, kinds, _, _)) in enumerate(impls)
        k in active && continue
        for n in bench_ns()
            write_row(io, impl, fn, kind, n, th, nothing, "unsupported", NaN)
        end
    end
    warm = test_matrix(kind, 6)
    for k in active                               # numba JIT compilation, first calls
        (_, _, _, _, prep, call) = impls[k]
        call(prep(kind, warm))
    end
    last = Dict{Int, Tuple{Float64, Int}}()
    for n in bench_ns()
        A = test_matrix(kind, n)
        ref = kind in ("Int01", "BigInt") ? permanent(BigInt, A) : permanent(A)
        for k in active
            (impl, fn, th, _, prep, call) = impls[k]
            pred = haskey(last, k) ? predict(last[k][1], last[k][2], n) : 0.0
            a = prep(kind, A)
            t = run_case(io, impl, fn, kind, n, th, () -> tojulia(kind, call(a)), ref, pred)
            isfinite(t) && (last[k] = (t, n))
        end
    end
end
close(io)
println("\nwrote ", joinpath(RESULTS, "python$SUFFIX.csv"))

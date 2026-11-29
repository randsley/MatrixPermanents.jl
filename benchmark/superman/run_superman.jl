# SUperman CPU mode (OpenMP Gray-code Ryser, Nijenhuis–Wilf form; double / complex<double>) on the
# same seeded matrices as run_julia.jl. Build it first with benchmark/superman/build.sh.
#
#     julia --project=benchmark benchmark/superman/run_superman.jl
#
# Environment: BENCH_NS, BENCH_MAX_SECONDS, BENCH_KINDS (as for the other runners), and
# SUPERMAN_THREADS (default: Sys.CPU_THREADS) for the multi-threaded runs.
# Writes benchmark/results/superman.csv and benchmark/results/machine_superman.toml.
#
# SUperman is a command-line program that reads a Matrix Market file. Each matrix is
# written once (entries printed with 17 significant digits, which round-trips Float64),
# and the program is run repeatedly. The time recorded is the one SUperman reports itself
# ("Computed in: … seconds", measured with omp_get_wtime around the permanent
# computation). It excludes reading the file and starting the process, so it is the
# fairest kernel-to-kernel comparison with the in-process timings of the other runners.

using MatrixPermanents, Printf

include(joinpath(@__DIR__, "..", "common.jl"))

const RESULTS = joinpath(@__DIR__, "..", "results")
const REPO = joinpath(@__DIR__, "..", "external", "superman")
const EXE = joinpath(REPO, "build", "SUPerman")
isfile(EXE) || error("$EXE not found; run benchmark/superman/build.sh first")
mkpath(RESULTS)
const WORK = mktempdir()

info = machine_info()
delete!(info, "julia_threads")
info["superman_commit"] = readchomp(`git -C $REPO rev-parse --short HEAD`)
info["superman_compiler"] = let cache = read(joinpath(REPO, "build", "CMakeCache.txt"), String)
    m = match(r"CMAKE_CXX_COMPILER:\w+=(.*)", cache)
    m === nothing ? "unknown" : first(split(readchomp(`$(strip(m[1])) --version`), '\n'))
end
const NTHREADS = parse(Int, get(ENV, "SUPERMAN_THREADS", string(Sys.CPU_THREADS)))
info["superman_threads"] = string(NTHREADS)
write_info(joinpath(RESULTS, "machine_superman.toml"), info)
println("Machine: ", info)

# Matrix Market coordinate file (1-based); zero entries are omitted, as SUperman skips them.
function write_mtx(path, A)
    n = size(A, 1)
    open(path, "w") do io
        nz = [(i, j) for i in 1:n for j in 1:n if !iszero(A[i, j])]
        println(io, n, " ", n, " ", length(nz))
        for (i, j) in nz
            a = A[i, j]
            if a isa Complex
                @printf(io, "%d %d %.17g %.17g\n", i, j, real(a), imag(a))
            else
                @printf(io, "%d %d %.17g\n", i, j, Float64(a))
            end
        end
    end
end

# SUperman writes a one-shot message file for its compile wrapper on every run and waits
# if a stale one exists, so remove it first.
clear_pipe() = foreach(f -> startswith(f, "wrapper_pipe") && rm(joinpath(REPO, "build", f)),
                       readdir(joinpath(REPO, "build")))

const RE_REAL = r"Permanent: ([^ ]+) - Computed in: ([^ ]+) seconds"
const RE_CPLX = r"Permanent: \(([^,]+),([^)]+)\) - Computed in: ([^ ]+) seconds"

# One run → (value, seconds). Throws if SUperman reports overflow or fails.
function superman(path, kind, threads)
    clear_pipe()
    cmd = `$EXE pid=1 repo_dir=$(REPO)/ filename=$path mode=cpu thread_count=$threads
           complex=$(kind == "ComplexF64") calculation_precision=dd`
    out = read(cmd, String)
    if kind == "ComplexF64"
        m = match(RE_CPLX, out)
        m === nothing && error("unexpected SUperman output:\n$out")
        return complex(parse(Float64, m[1]), parse(Float64, m[2])), parse(Float64, m[3])
    end
    m = match(RE_REAL, out)
    m === nothing && error("unexpected SUperman output:\n$out")
    return parse(Float64, m[1]), parse(Float64, m[2])
end

# Minimum of SUperman's own timings, with the same repetition policy as `measure`:
# up to 100 runs / 10 s for calls under 1 s, best of two under 30 s, otherwise one run.
function measure_superman(path, kind, threads, first_time)
    best = first_time
    if first_time < 1.0
        t_end = time() + 10.0
        for _ in 1:99
            time() > t_end && break
            best = min(best, superman(path, kind, threads)[2])
        end
    elseif first_time < 30.0
        best = min(best, superman(path, kind, threads)[2])
    end
    return (; time = best, allocs = -1, bytes = -1)
end

# run_case equivalent for an external timing (status rules as in common.jl).
function run_external(io, kind, n, threads, path, ref, predicted)
    if predicted > max_seconds()
        write_row(io, "SUperman", "cpu", kind, n, threads, nothing, "skipped", NaN)
        return Inf
    end
    val, t1 = try
        superman(path, kind, threads)
    catch e
        write_row(io, "SUperman", "cpu", kind, n, threads, nothing, "error:" * string(nameof(typeof(e))), NaN)
        return Inf
    end
    t = measure_superman(path, kind, threads, t1)
    err = kind == "ComplexF64" ? Float64(abs(val - ref) / abs(ref)) : relerr(val, ref)
    exact = kind == "Int01"
    status = exact ? (err == 0 ? "ok" : err < 1e-10 ? "approx" : "wrong") : (err < 1e-6 ? "ok" : "wrong")
    write_row(io, "SUperman", "cpu", kind, n, threads, t, status, err)
    return t.time
end

io = open_csv(joinpath(RESULTS, "superman.csv"))
threadset = NTHREADS == 1 ? [1] : [1, NTHREADS]
for kind in bench_kinds()
    println("\n== $kind ==")
    if kind == "BigInt"
        # SUperman computes in double (or GMP floating point of a chosen mantissa width),
        # never exactly over the integers.
        for th in threadset, n in bench_ns()
            write_row(io, "SUperman", "cpu", kind, n, th, nothing, "unsupported", NaN)
        end
        continue
    end
    last = Dict{Int, Tuple{Float64, Int}}()
    for n in bench_ns()
        A = test_matrix(kind, n)
        ref = kind == "Int01" ? permanent(BigInt, A) : permanent(A)
        path = joinpath(WORK, "$(kind)_$n.mtx")
        write_mtx(path, A)
        for th in threadset
            pred = haskey(last, th) ? predict(last[th][1], last[th][2], n) : 0.0
            t = run_external(io, kind, n, th, path, ref, pred)
            isfinite(t) && (last[th] = (t, n))
        end
    end
end
close(io)
clear_pipe()
println("\nwrote ", joinpath(RESULTS, "superman.csv"))

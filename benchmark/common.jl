# Shared benchmark harness: seeded test matrices, timing with a time budget, CSV output.
# Included by run_julia.jl and python/run_python.jl, so every implementation sees
# bit-identical inputs (same Julia version and seed).

using Random, Printf, BenchmarkTools

const ELTYPES = ("Float64", "ComplexF64", "Int01", "BigInt")

# Input kinds to run: ENV["BENCH_KINDS"] = "Int01,BigInt" (default: all). Rows of other
# kinds already in the CSV are kept, so a partial re-run updates the results in place.
bench_kinds() = haskey(ENV, "BENCH_KINDS") ? Tuple(String.(split(ENV["BENCH_KINDS"], ','))) : ELTYPES

# n values: ENV["BENCH_NS"] = "16:2:28" (default) or any Julia range/vector expression.
bench_ns() = collect(eval(Meta.parse(get(ENV, "BENCH_NS", "16:2:28"))))

# Skip a configuration when its predicted time exceeds this many seconds.
max_seconds() = parse(Float64, get(ENV, "BENCH_MAX_SECONDS", "120"))

"""
    test_matrix(kind, n)

Deterministic n×n benchmark input:
`Float64`/`ComplexF64`: i.i.d. standard (complex) normal scaled by 1/√n;
`Int01`: Bernoulli(1/2) 0/1 entries (`Matrix{Int}`);
`BigInt`: uniform integers in [-2^62, 2^62] (`Matrix{BigInt}`), which forces GMP arithmetic.
"""
function test_matrix(kind::AbstractString, n::Integer)
    rng = Xoshiro(7919 * n + findfirst(==(kind), ELTYPES))
    kind == "Float64" && return randn(rng, n, n) ./ sqrt(n)
    kind == "ComplexF64" && return randn(rng, ComplexF64, n, n) ./ sqrt(n)
    kind == "Int01" && return rand(rng, 0:1, n, n)
    kind == "BigInt" && return big.(rand(rng, -(2^62):2^62, n, n))
    throw(ArgumentError("unknown kind $kind"))
end

"""
    measure(f) -> (; time, allocs, bytes)

Minimum wall time of `f()`. Fast calls (< 1 s) go through BenchmarkTools, with up to
10 s of samples. Slower calls are repeated once (if < 30 s) and the minimum is taken.
`f` must already be compiled.
"""
function measure(f)
    t0 = @timed f()
    if t0.time < 1.0
        b = @benchmark $f() samples = 100 evals = 1 seconds = 10
        m = minimum(b)
        return (; time = m.time / 1e9, allocs = m.allocs, bytes = m.memory)
    end
    best = t0
    if t0.time < 30.0
        t1 = @timed f()
        t1.time < best.time && (best = t1)
    end
    return (; time = best.time, allocs = -1, bytes = best.bytes)
end

# Relative error of `x` against the reference permanent `ref`. `x` may be a float
# approximation of an exact value.
function relerr(x, ref)
    r = big(ref)
    iszero(r) && return Float64(abs(big(x)))
    return Float64(abs(big(x) - r) / abs(r))
end

const CSV_HEADER = "impl,function,eltype,n,threads,time_s,allocs,bytes,status,relerr"

function open_csv(path)
    kinds = bench_kinds()
    keep = String[]
    if isfile(path) && kinds != ELTYPES
        keep = [l for l in readlines(path)[2:end] if !(split(l, ',')[3] in kinds)]
    end
    io = open(path, "w")
    println(io, CSV_HEADER)
    foreach(l -> println(io, l), keep)
    return io
end

function write_row(io, impl, fn, eltype, n, threads, t, status, err)
    @printf(io, "%s,%s,%s,%d,%d,%.6e,%d,%d,%s,%.3e\n", impl, fn, eltype, n, threads,
            t === nothing ? NaN : t.time, t === nothing ? -1 : t.allocs,
            t === nothing ? -1 : t.bytes, status, err)
    flush(io)
    @printf("  %-18s %-16s %-10s n=%2d threads=%d  %10s  %s  relerr=%.1e\n", impl, fn, eltype, n,
            threads, t === nothing ? "—" : @sprintf("%.4f s", t.time), status, err)
end

"""
    run_case(io, impl, fn, kind, n, threads, f, ref, predicted)

Time `f()` (already warmed up on a small input), check it against `ref` and write a row.
Skipped (`status = skipped`) when `predicted` exceeds the time budget. Errors are recorded
(`status = error:<Type>`), as are inexact or wrong results (see below).
"""
function run_case(io, impl, fn, kind, n, threads, f, ref, predicted)
    if predicted > max_seconds()
        write_row(io, impl, fn, kind, n, threads, nothing, "skipped", NaN)
        return Inf
    end
    local val
    try
        val = f()
    catch e
        write_row(io, impl, fn, kind, n, threads, nothing, "error:" * string(nameof(typeof(e))), NaN)
        return Inf
    end
    t = measure(f)
    err = relerr(val, ref)
    exact = kind in ("Int01", "BigInt")
    # exact inputs: "ok" only for the exact integer; "approx" for a floating-point answer
    # within 1e-10 (e.g. a BigFloat or Float64 result), "wrong" beyond that.
    status = exact ? (err == 0 ? "ok" : err < 1e-10 ? "approx" : "wrong") :
                     (err < 1e-6 ? "ok" : "wrong")
    write_row(io, impl, fn, kind, n, threads, t, status, err)
    return t.time
end

# Time grows by ≈ 4.4× per +2 in n (2^2 terms × (n+2)/n work per term).
predict(prev_time, prev_n, n) = prev_time * 2.0^(n - prev_n) * n / prev_n

function machine_info()
    cpu = Sys.cpu_info()[1].model
    perf = try
        p = readchomp(`sysctl -n hw.perflevel0.physicalcpu`)
        e = readchomp(`sysctl -n hw.perflevel1.physicalcpu`)
        " ($p performance + $e efficiency cores)"
    catch
        ""
    end
    os = try
        Sys.isapple() ? "macOS " * readchomp(`sw_vers -productVersion`) : string(Sys.KERNEL, " ", Sys.MACHINE)
    catch
        string(Sys.KERNEL)
    end
    return Dict(
        "cpu" => cpu * perf,
        "logical_cores" => string(Sys.CPU_THREADS),
        "memory_gb" => @sprintf("%.0f", Sys.total_memory() / 2^30),
        "os" => os,
        "julia" => string(VERSION),
        "julia_threads" => string(Threads.nthreads()),
    )
end

function write_info(path, info::Dict)
    open(path, "w") do io
        for k in sort!(collect(keys(info)))
            println(io, k, " = ", repr(info[k]))
        end
    end
end

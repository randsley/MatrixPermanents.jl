# R baseline: expperm::ryser (Powell 2019, CRAN), the only CRAN function found that
# returns a matrix permanent. It is a pure-R Ryser loop that also accumulates the n×n
# expected permutation matrix (copying and rescaling A at every term), so it does
# O(n²) work per term against O(n) for a permanent-only Ryser; its timings are labelled
# accordingly in the report. (The package's Rcpp ryser_cpp does not return the
# permanent.) Install first with `Rscript benchmark/r/install.R`.
#
#     julia --project=benchmark benchmark/r/run_r.jl
#
# Environment: BENCH_NS, BENCH_MAX_SECONDS, BENCH_KINDS (as for the other runners).
# Writes benchmark/results/r.csv and benchmark/results/machine_r.toml.
#
# Each matrix is written once (%.17g, which round-trips Float64) and timed inside R by
# benchmark/r/bench.R, which excludes R start-up and reading the file.

using MatrixPermanents, Printf

include(joinpath(@__DIR__, "..", "common.jl"))

const RESULTS = joinpath(@__DIR__, "..", "results")
const RLIB = normpath(joinpath(@__DIR__, "..", "external", "R-lib"))
const BENCH = joinpath(@__DIR__, "bench.R")
isdir(joinpath(RLIB, "expperm")) || error("expperm not found in $RLIB; run `Rscript benchmark/r/install.R` first")
mkpath(RESULTS)
const WORK = mktempdir()

info = machine_info()
delete!(info, "julia_threads")
rver(expr) = readchomp(`Rscript -e "cat($expr)"`)
info["R"] = rver("R.version.string")
info["expperm"] = rver("as.character(packageVersion('expperm', lib.loc = '$RLIB'))")
write_info(joinpath(RESULTS, "machine_r.toml"), info)
println("Machine: ", info)

function write_matrix(path, A)
    open(path, "w") do io
        parts = eltype(A) <: Complex ? (real.(A), imag.(A)) : (Float64.(A),)
        for P in parts, i in axes(P, 1)
            println(io, join((@sprintf("%.17g", x) for x in P[i, :]), ' '))
        end
    end
end

function rbench(path, kind)
    out = read(`Rscript $BENCH $RLIB $path $kind`, String)
    mv = match(r"VALUE (\S+) (\S+)", out)
    mt = match(r"TIME (\S+)", out)
    (mv === nothing || mt === nothing) && error("unexpected R output:\n$out")
    re, im = parse(Float64, mv[1]), parse(Float64, mv[2])
    return (kind == "ComplexF64" ? complex(re, im) : re), parse(Float64, mt[1])
end

const IMPL, FN = "expperm", "ryser"

io = open_csv(joinpath(RESULTS, "r.csv"))
for kind in bench_kinds()
    println("\n== $kind ==")
    if kind == "BigInt"                         # R has no exact big-integer matrices here
        foreach(n -> write_row(io, IMPL, FN, kind, n, 1, nothing, "unsupported", NaN), bench_ns())
        continue
    end
    last = nothing
    for n in bench_ns()
        if last !== nothing && predict(last[1], last[2], n) * n / last[2] > max_seconds()
            write_row(io, IMPL, FN, kind, n, 1, nothing, "skipped", NaN)   # O(n²·2ⁿ)
            continue
        end
        A = test_matrix(kind, n)
        ref = kind == "Int01" ? permanent(BigInt, A) : permanent(A)
        path = joinpath(WORK, "$(kind)_$n.txt")
        write_matrix(path, A)
        val, t = try
            rbench(path, kind)
        catch e
            write_row(io, IMPL, FN, kind, n, 1, nothing, "error:" * string(nameof(typeof(e))), NaN)
            continue
        end
        err = kind == "ComplexF64" ? Float64(abs(val - ref) / abs(ref)) : relerr(val, ref)
        status = kind == "Int01" ? (err == 0 ? "ok" : err < 1e-10 ? "approx" : "wrong") :
                                   (err < 1e-6 ? "ok" : "wrong")
        write_row(io, IMPL, FN, kind, n, 1, (; time = t, allocs = -1, bytes = -1), status, err)
        last = (t, n)
    end
end
close(io)
println("\nwrote ", joinpath(RESULTS, "r.csv"))

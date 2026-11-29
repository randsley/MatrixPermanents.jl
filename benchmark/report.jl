# Turn benchmark/results/{julia,python}.csv into
#   benchmark/results/RESULTS.md                   (tables + machine specs)
#   benchmark/results/benchmarks-{light,dark}.png  (plots)
#   docs/src/benchmarks.md, docs/src/assets/benchmarks-{light,dark}.png
#
#     julia --project=benchmark benchmark/report.jl

using CairoMakie, Printf

const ROOT = dirname(@__DIR__)
const RES = joinpath(@__DIR__, "results")

# ------------------------------------------------------------------ load data

struct Row
    impl::String
    fn::String
    eltype::String
    n::Int
    threads::Int
    time::Float64
    allocs::Int
    bytes::Int
    status::String
    relerr::Float64
end

function load_rows(path)
    isfile(path) || return Row[]
    lines = readlines(path)
    rows = Row[]
    for l in lines[2:end]
        f = split(l, ',')
        push!(rows, Row(f[1], f[2], f[3], parse(Int, f[4]), parse(Int, f[5]), parse(Float64, f[6]),
                        parse(Int, f[7]), parse(Int, f[8]), f[9], parse(Float64, f[10])))
    end
    return rows
end

function load_info(path)
    d = Dict{String, String}()
    isfile(path) || return d
    for l in readlines(path)
        k, v = strip.(split(l, '='; limit = 2))
        d[k] = strip(unescape_string(chop(v; head = 1, tail = 1)), '"')
    end
    return d
end

rows = vcat(load_rows(joinpath(RES, "julia.csv")), load_rows(joinpath(RES, "python.csv")))
isempty(rows) && error("no results found in $RES; run benchmark/run_all.sh first")
jinfo = load_info(joinpath(RES, "machine_julia.toml"))
pinfo = load_info(joinpath(RES, "machine_python.toml"))
nthreads = maximum(r.threads for r in rows)

# Columns: (label, impl, function, threads). The order is fixed and also fixes plot colours.
columns = [
    ("MatrixPermanents ($nthreads threads)", "MatrixPermanents", "permanent", nthreads),
    ("MatrixPermanents (1 thread)", "MatrixPermanents", "permanent", 1),
    ("Permanents.jl ryser", "Permanents.jl", "ryser", 1),
    ("Permanents.jl fast_glynn_perm", "Permanents.jl", "fast_glynn_perm", 1),
    ("thewalrus perm (bbfg)", "thewalrus", "perm(bbfg)", 1),
    ("thewalrus perm (ryser)", "thewalrus", "perm(ryser)", 1),
    ("qc-permanent opt", "qc-permanent", "opt", 1),
    ("qc-permanent glynn", "qc-permanent", "glynn", 1),
    ("qc-permanent ryser", "qc-permanent", "ryser", 1),
]
filter!(c -> any(r -> (r.impl, r.fn, r.threads) == c[2:4], rows), columns)

const KIND_TITLE = Dict(
    "Float64" => "Float64, randn/√n",
    "ComplexF64" => "ComplexF64, randn/√n",
    "Int01" => "0/1 integers, exact result required",
    "BigInt" => "BigInt, entries in [−2⁶², 2⁶²], exact result required",
)
kinds = [k for k in ("Float64", "ComplexF64", "Int01", "BigInt") if any(r -> r.eltype == k, rows)]
ns = sort!(unique(r.n for r in rows))

lookup(kind, n, c) = findfirst(r -> r.eltype == kind && r.n == n && (r.impl, r.fn, r.threads) == c[2:4], rows)

fmt_time(t) = t < 1e-3 ? @sprintf("%.0f µs", 1e6t) : t < 1 ? @sprintf("%.1f ms", 1e3t) : @sprintf("%.2f s", t)

function cell(r::Row)
    r.status == "ok" && return fmt_time(r.time)
    r.status == "approx" && return fmt_time(r.time) * " ≈"
    r.status == "wrong" && return fmt_time(r.time) * " ✗"
    r.status == "skipped" && return "—"
    r.status == "unsupported" && return "n/a"
    startswith(r.status, "error:") && return "error"
    return r.status
end

# ------------------------------------------------------------------ tables

function kind_table(io, kind)
    cols = [c for c in columns if any(n -> lookup(kind, n, c) !== nothing, ns)]
    println(io, "| n | ", join(first.(cols), " | "), " |")
    println(io, "|---:|", repeat("---:|", length(cols)))
    for n in ns
        cells = String[]
        for c in cols
            i = lookup(kind, n, c)
            push!(cells, i === nothing ? "" : cell(rows[i]))
        end
        all(isempty, cells) && continue
        println(io, "| ", n, " | ", join(cells, " | "), " |")
    end
end

# Speed-up of MatrixPermanents over the fastest *correct* competitor, per kind, at the
# largest n where both have a correct measurement.
function speedup_rows()
    out = Tuple{String, Int, String, Float64, Float64, Float64}[]
    for kind in kinds
        best = nothing
        for n in reverse(ns)
            mine1 = lookup(kind, n, columns[findfirst(c -> c[2] == "MatrixPermanents" && c[4] == 1, columns)])
            mineT = lookup(kind, n, columns[1])
            (mine1 === nothing || rows[mine1].status != "ok") && continue
            comp = [rows[i] for c in columns if c[2] != "MatrixPermanents"
                    for i in (lookup(kind, n, c),) if i !== nothing && rows[i].status == "ok"]
            isempty(comp) && continue
            fastest = comp[argmin([r.time for r in comp])]
            tT = mineT === nothing ? NaN : rows[mineT].time
            best = (KIND_TITLE[kind], n, fastest.impl * " " * fastest.fn, fastest.time,
                    fastest.time / rows[mine1].time, fastest.time / tT)
            break
        end
        best === nothing || push!(out, best)
    end
    return out
end

function write_report(io; docs::Bool)
    println(io, docs ? "# Benchmarks\n" : "# MatrixPermanents.jl benchmark results\n")
    println(io, """
        All implementations get bit-identical inputs: seeded n×n matrices from
        `benchmark/common.jl`. Each time is the minimum over repeated runs: BenchmarkTools
        for calls under 1 s, otherwise the best of two. Every result is checked against
        the exact permanent (integer inputs) or against MatrixPermanents (floating point,
        relative tolerance 1e-6).

        **Legend:** `✗` = wrong result (for example silent Int overflow); `≈` = floating-point
        approximation of an exact integer permanent; `error` = threw (for example
        `InexactError`); `n/a` = element type not supported; `—` = skipped because the
        predicted time exceeded the $(get(ENV, "BENCH_MAX_SECONDS", "120")) s budget.
        Permanents.jl, thewalrus and qc-permanent are single-threaded. For integer inputs,
        MatrixPermanents is called as `permanent(BigInt, A)`. `permanent(A)` would return
        an `Int` and raise `OverflowError` once the exact permanent exceeds `typemax(Int)`.
        """)
    println(io, "## Machine\n")
    println(io, "| | |\n|---|---|")
    for (k, lbl) in (("cpu", "CPU"), ("logical_cores", "Logical cores"), ("memory_gb", "Memory (GB)"),
                     ("os", "OS"), ("julia", "Julia"), ("julia_threads", "Julia threads (multi-threaded runs)"),
                     ("MatrixPermanents", "MatrixPermanents.jl"), ("Permanents", "Permanents.jl"))
        haskey(jinfo, k) && println(io, "| ", lbl, " | ", jinfo[k], " |")
    end
    for (k, lbl) in (("python", "Python"), ("numpy", "NumPy"), ("numba", "Numba"),
                     ("thewalrus", "thewalrus"), ("qc-permanent", "qc-permanent"))
        haskey(pinfo, k) && println(io, "| ", lbl, " | ", first(split(pinfo[k], ' ')), " |")
    end
    println(io)
    sp = speedup_rows()
    if !isempty(sp)
        println(io, "## Summary\n")
        println(io, "Speed-up of MatrixPermanents over the fastest *correct* other implementation, at the largest n where both produced a correct result:\n")
        println(io, "| input | n | fastest other (time) | speed-up, 1 thread | speed-up, $nthreads threads |")
        println(io, "|---|---:|---|---:|---:|")
        for (k, n, who, t, s1, sT) in sp
            @printf(io, "| %s | %d | %s (%s) | %.1f× | %.1f× |\n", k, n, who, fmt_time(t), s1, sT)
        end
        println(io)
    end
    if docs
        println(io, "```@raw html")
        println(io, """<img class="docs-light-only" src="../assets/benchmarks-light.png" alt="Benchmark times versus n, log scale, one panel per input type">""")
        println(io, """<img class="docs-dark-only" src="../assets/benchmarks-dark.png" alt="Benchmark times versus n, log scale, one panel per input type">""")
        println(io, "```\n")
    else
        println(io, "![Benchmark times](benchmarks-light.png)\n")
    end
    println(io, "Only correct results are plotted. Each other library is shown by its fastest correct function at each n. The tables below list every measurement.\n")
    for kind in kinds
        println(io, "## ", KIND_TITLE[kind], "\n")
        kind_table(io, kind)
        println(io)
    end
    println(io, """
        ## Not included

        * **SUperman** (Elbek, Taşyaran, Uçar & Kaya, *Comput. Phys. Commun.* 2026,
          [github.com/SU-HPC/superman](https://github.com/SU-HPC/superman), MIT) is
          primarily a CUDA code. Its CPU mode is an OpenMP Gray-code Ryser that its
          authors describe as "very slow". It officially requires Linux and needs GCC with
          OpenMP plus GMP. It has not been built or measured on this machine.
        * **Lundow & Markström** (*J. Comput. Phys.* 2022, Fortran + OpenMP/MPI): the
          download page cited in the paper (`abel.math.umu.se/~klasm/PERM/`) returns 404,
          and no public copy of the code could be found.

        ## Reproducing

        ```
        benchmark/run_all.sh                       # n = 16:2:28, 120 s budget per call
        BENCH_NS=16:28 BENCH_MAX_SECONDS=600 benchmark/run_all.sh
        ```

        The script instantiates `benchmark/` (Julia: MatrixPermanents, Permanents.jl,
        BenchmarkTools, CairoMakie) and `benchmark/python/` (PythonCall + CondaPkg, with
        thewalrus and qc-permanent from conda-forge/PyPI). It then runs the Julia and Python
        benchmarks one after the other and regenerates this page.
        """)
end

open(io -> write_report(io; docs = false), joinpath(RES, "RESULTS.md"), "w")
open(io -> write_report(io; docs = true), joinpath(ROOT, "docs", "src", "benchmarks.md"), "w")

# ------------------------------------------------------------------ plots
#
# Small multiples, one panel per input type, on one log-time axis each. Colours follow
# the implementation (fixed slot order, validated for CVD in light and dark mode),
# with a distinct marker shape per series as secondary encoding.

const THEMES = Dict(
    :light => (surface = colorant"#ffffff", text = colorant"#191919", text2 = colorant"#666666",
               grid = colorant"#e6e6e6",
               series = [colorant"#257de0", colorant"#f47230", colorant"#00b894", colorant"#f2a600",
                         colorant"#ee7fac", colorant"#008a17"]),
    :dark => (surface = colorant"#191919", text = colorant"#efefef", text2 = colorant"#9c9c9c",
              grid = colorant"#333333",
              series = [colorant"#338ced", colorant"#e76624", colorant"#00a888", colorant"#d28e05",
                        colorant"#e24d8b", colorant"#0aac23"]),
)
const MARKERS = [:circle, :rect, :diamond, :utriangle, :dtriangle, :pentagon]

# Series: MatrixPermanents (all threads, 1 thread), then for each other library its
# fastest *correct* function at each n, so no library is shown worse than it is.
const SERIES = [
    ("MatrixPermanents ($nthreads threads)", [c for c in columns if c[2] == "MatrixPermanents" && c[4] == nthreads]),
    ("MatrixPermanents (1 thread)", [c for c in columns if c[2] == "MatrixPermanents" && c[4] == 1]),
    ("Permanents.jl (best of ryser, fast_glynn_perm)", [c for c in columns if c[2] == "Permanents.jl"]),
    ("thewalrus (best of bbfg, ryser)", [c for c in columns if c[2] == "thewalrus"]),
    ("qc-permanent (best of opt, glynn, ryser)", [c for c in columns if c[2] == "qc-permanent"]),
]
plotted = [s for s in SERIES if !isempty(s[2])]

function series_points(kind, cols)
    pts = Tuple{Int, Float64}[]
    for n in ns
        ts = [rows[i].time for c in cols for i in (lookup(kind, n, c),) if i !== nothing && rows[i].status == "ok"]
        isempty(ts) || push!(pts, (n, minimum(ts)))
    end
    return pts
end

function make_plot(mode)
    th = THEMES[mode]
    set_theme!(Theme(fontsize = 15, textcolor = th.text, backgroundcolor = th.surface,
                     Axis = (backgroundcolor = th.surface, xgridcolor = th.grid, ygridcolor = th.grid,
                             xgridwidth = 1, ygridwidth = 1, topspinevisible = false, rightspinevisible = false,
                             leftspinecolor = th.text2, bottomspinecolor = th.text2,
                             xtickcolor = th.text2, ytickcolor = th.text2,
                             xticklabelcolor = th.text2, yticklabelcolor = th.text2,
                             xlabelcolor = th.text2, ylabelcolor = th.text2, titlecolor = th.text),
                     Legend = (backgroundcolor = th.surface, framevisible = false, labelcolor = th.text)))
    fig = Figure(size = (1200, 900))
    for (p, kind) in enumerate(kinds)
        ax = Axis(fig[(p - 1) ÷ 2 + 1, (p - 1) % 2 + 1]; title = KIND_TITLE[kind], titlealign = :left,
                  xlabel = "n", ylabel = "time (s)", yscale = log10, xticks = ns,
                  yminorticksvisible = false)
        for (s, (label, cols)) in enumerate(plotted)
            pts = series_points(kind, cols)
            isempty(pts) && continue
            lines!(ax, first.(pts), last.(pts); color = th.series[s], linewidth = 2)
            scatter!(ax, first.(pts), last.(pts); color = th.series[s], marker = MARKERS[s],
                     markersize = 10, strokecolor = th.surface, strokewidth = 2)
        end
    end
    elems = [[LineElement(color = THEMES[mode].series[s], linewidth = 2),
              MarkerElement(color = THEMES[mode].series[s], marker = MARKERS[s], markersize = 10,
                            strokecolor = THEMES[mode].surface, strokewidth = 2)] for s in eachindex(plotted)]
    Legend(fig[3, 1:2], elems, first.(plotted); orientation = :horizontal, nbanks = 2, tellheight = true)
    Label(fig[0, 1:2], "Matrix permanent: time vs n (log scale; only correct results shown)";
          fontsize = 18, halign = :left, color = th.text, tellwidth = false)
    return fig
end

for mode in (:light, :dark)
    fig = make_plot(mode)
    for dir in (RES, joinpath(ROOT, "docs", "src", "assets"))
        mkpath(dir)
        save(joinpath(dir, "benchmarks-$(mode).png"), fig; px_per_unit = 2)
    end
end
println("wrote ", joinpath(RES, "RESULTS.md"), ", docs/src/benchmarks.md and plots")

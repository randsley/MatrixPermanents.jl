# Turn benchmark/results/{julia,python,python_piquasso,r,superman,gpu,repeated}.csv into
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

rows = vcat(load_rows(joinpath(RES, "julia.csv")), load_rows(joinpath(RES, "python.csv")),
            load_rows(joinpath(RES, "python_piquasso.csv")), load_rows(joinpath(RES, "r.csv")),
            load_rows(joinpath(RES, "superman.csv")), load_rows(joinpath(RES, "gpu.csv")),
            load_rows(joinpath(RES, "cuda.csv")))
reprows = load_rows(joinpath(RES, "repeated.csv"))
isempty(rows) && error("no results found in $RES; run benchmark/run_all.sh first")
jinfo = load_info(joinpath(RES, "machine_julia.toml"))
pinfo = load_info(joinpath(RES, "machine_python.toml"))
sinfo = load_info(joinpath(RES, "machine_superman.toml"))
ginfo = load_info(joinpath(RES, "machine_gpu.toml"))
cinfo = load_info(joinpath(RES, "machine_cuda.toml"))
qinfo = load_info(joinpath(RES, "machine_python_piquasso.toml"))
rinfo = load_info(joinpath(RES, "machine_r.toml"))
nthreads = maximum(r.threads for r in rows)
xqthreads = maximum((r.threads for r in rows if r.impl == "exqalibur"); init = 1)

# Columns: (label, impl, function, threads). The order is fixed and also fixes plot colours.
columns = [
    ("MatrixPermanents ($nthreads threads)", "MatrixPermanents", "permanent", nthreads),
    ("MatrixPermanents (1 thread)", "MatrixPermanents", "permanent", 1),
    ("MatrixPermanents (Metal GPU)", "MatrixPermanents", "metal", 0),
    ("MatrixPermanents (CUDA GPU)", "MatrixPermanents", "cuda", 0),
    ("Permanents.jl ryser", "Permanents.jl", "ryser", 1),
    ("Permanents.jl fast_glynn_perm", "Permanents.jl", "fast_glynn_perm", 1),
    ("thewalrus perm (bbfg)", "thewalrus", "perm(bbfg)", 1),
    ("thewalrus perm (ryser)", "thewalrus", "perm(ryser)", 1),
    ("qc-permanent opt", "qc-permanent", "opt", 1),
    ("qc-permanent glynn", "qc-permanent", "glynn", 1),
    ("qc-permanent ryser", "qc-permanent", "ryser", 1),
    ("exqalibur ($xqthreads threads)", "exqalibur", "permanent", xqthreads),
    ("exqalibur (1 thread)", "exqalibur", "permanent", 1),
    ("piquasso", "piquasso", "permanent", 1),
    ("SUperman cpu ($nthreads threads)", "SUperman", "cpu", nthreads),
    ("SUperman cpu (1 thread)", "SUperman", "cpu", 1),
    ("SymPy Matrix.per", "sympy", "Matrix.per", 1),
    ("R expperm ryser †", "expperm", "ryser", 1),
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
# largest n where both have a correct measurement. Like for like: MatrixPermanents on one
# thread against the fastest single-threaded result; on all threads against the fastest
# result of any thread count.
function fastest_other(kind, n; single::Bool)
    comp = [rows[i] for c in columns if c[2] != "MatrixPermanents" && (!single || c[4] == 1)
            for i in (lookup(kind, n, c),) if i !== nothing && rows[i].status == "ok"]
    return isempty(comp) ? nothing : comp[argmin([r.time for r in comp])]
end

function speedup_rows()
    out = []
    c1 = columns[findfirst(c -> c[2] == "MatrixPermanents" && c[4] == 1, columns)]
    cT = columns[1]
    for kind in kinds, (single, mine) in ((true, c1), (false, cT))
        for n in reverse(ns)
            i = lookup(kind, n, mine)
            (i === nothing || rows[i].status != "ok") && continue
            other = fastest_other(kind, n; single)
            other === nothing && continue
            push!(out, (kind = KIND_TITLE[kind], n = n, single = single, who = other,
                        mine = rows[i].time, speedup = other.time / rows[i].time))
            break
        end
    end
    return out
end

label(r::Row) = r.impl * " " * r.fn * (r.threads > 1 ? " ($(r.threads) threads)" : "")

# ------------------------------------------------------------------ repeated rows

const REP_TITLE = Dict("rows8" => "8 distinct rows, each repeated n/8 times",
                       "mu2" => "every row repeated twice (n/2 distinct rows)")

function repeated_section(cite)
    isempty(reprows) && return ""
    io = IOBuffer()
    println(io, """
        ## Repeated rows

        Complex Gaussian matrices whose rows take only t distinct values, the shape of
        boson-sampling amplitudes with several photons in one mode. MatrixPermanents'
        `:multiset` series sums over the multiplicities, ∏(μₖ + 1) terms instead of
        2ⁿ⁻¹ (see [Algorithms](algorithms.md)); `:auto` should choose it on its own.
        piquasso implements the same idea in Glynn form
        $(cite("Morse2024", "(Morse et al., 2024)")) and is given the t distinct rows and their
        multiplicities directly, built outside the timing; MatrixPermanents is given the
        full n×n matrix, and detecting the repetitions is part of its time. Dense Glynn
        and piquasso with unit multiplicities show what the structure saves. The
        reference is MatrixPermanents' `:multiset` result
        (`benchmark/python/run_repeated.jl`). Where piquasso is marked `✗`, it was
        checked separately against a 256-bit `BigFloat` evaluation: for 8 rows × 6 at
        n = 48, piquasso's relative error is 2.8 × 10², and MatrixPermanents' `Float64`
        result agrees with the reference to 1 × 10⁻¹¹. The cause inside piquasso was not
        investigated.
        """)
    impls = unique((r.impl, r.fn, r.threads) for r in reprows)
    lbl((i, f, t)) = (i == "piquasso" ? "piquasso " * replace(f, "permanent " => "") : "MatrixPermanents `$f`") *
                     (t > 1 ? " ($t threads)" : " (1 thread)")
    for name in ("rows8", "mu2")
        sub = [r for r in reprows if r.eltype == name]
        isempty(sub) && continue
        println(io, "### ", REP_TITLE[name], "\n")
        println(io, "| n | ", join(lbl.(impls), " | "), " |")
        println(io, "|---:|", repeat("---:|", length(impls)))
        for n in sort!(unique(r.n for r in sub))
            cells = [let i = findfirst(r -> r.n == n && (r.impl, r.fn, r.threads) == c, sub)
                         i === nothing ? "" : cell(sub[i])
                     end for c in impls]
            all(c -> c in ("", "—"), cells) && continue
            println(io, "| ", n, " | ", join(cells, " | "), " |")
        end
        println(io)
    end
    return String(take!(io))
end

function write_report(io; docs::Bool)
    # Citations: DocumenterCitations links on the docs page, plain text in RESULTS.md.
    cite(key, plain) = docs ? "[$key](@cite)" : plain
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
        Permanents.jl, thewalrus $(cite("Gupt2019", "(Gupt, Izaac & Quesada, *JOSS* 4, 1705, 2019)")), qc-permanent,
        piquasso $(cite("Kolarovszki2025", "(Kolarovszki et al., *Quantum* 9, 1708, 2025)")), SymPy and R's expperm
        are single-threaded; exqalibur (the compiled core of Perceval $(cite("Heurtel2023", "(Heurtel et al., *Quantum* 7, 931, 2023)"))),
        SUperman (OpenMP) and MatrixPermanents are measured on 1 thread and on all threads.
        `†` marks expperm, which does extra work per term (see the R section). For integer inputs,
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
                     ("thewalrus", "thewalrus"), ("qc-permanent", "qc-permanent"),
                     ("exqalibur", "exqalibur"), ("sympy", "SymPy"))
        haskey(pinfo, k) && println(io, "| ", lbl, " | ", first(split(pinfo[k], ' ')), " |")
    end
    haskey(qinfo, "piquasso") && println(io, "| piquasso | ", qinfo["piquasso"], " |")
    haskey(rinfo, "R") && println(io, "| R | ", replace(rinfo["R"], "R version " => ""), " |")
    haskey(rinfo, "expperm") && println(io, "| expperm (CRAN) | ", rinfo["expperm"], " |")
    haskey(ginfo, "gpu") &&
        println(io, "| GPU (Metal) | ", ginfo["gpu"], ", Metal.jl ", get(ginfo, "metal_jl", "?"), " |")
    haskey(cinfo, "gpu") &&
        println(io, "| GPU (CUDA) | ", cinfo["gpu"], ", CUDA.jl ", get(cinfo, "cuda_jl", "?"),
                " (different machine: ", strip(get(cinfo, "cpu", "?")), ", ",
                startswith(get(cinfo, "os", ""), "NT") ? "Windows" : get(cinfo, "os", "?"),
                ", Julia ", get(cinfo, "julia", "?"), ") |")
    haskey(sinfo, "superman_commit") &&
        println(io, "| SUperman | commit `", sinfo["superman_commit"], "`, built with ", sinfo["superman_compiler"], " |")
    println(io)
    sp = speedup_rows()
    if !isempty(sp)
        println(io, "## Summary\n")
        println(io, "Speed-up of MatrixPermanents over the fastest *correct* other implementation, at the largest n where both produced a correct result. The single-threaded row compares single-threaded runs only; the multi-threaded row compares against the fastest result at any thread count.\n")
        println(io, "| input | MatrixPermanents | n | time | fastest other (time) | speed-up |")
        println(io, "|---|---|---:|---:|---|---:|")
        for r in sp
            @printf(io, "| %s | %s | %d | %s | %s (%s) | %.1f× |\n", r.kind,
                    r.single ? "1 thread" : "$nthreads threads", r.n, fmt_time(r.mine), label(r.who),
                    fmt_time(r.who.time), r.speedup)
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
    println(io, "Only correct results are plotted. Each other library is shown by its fastest correct function at each n; SymPy and R are in the tables only. The tables below list every measurement.\n")
    for kind in kinds
        println(io, "## ", KIND_TITLE[kind], "\n")
        kind_table(io, kind)
        println(io)
    end
    println(io, """
        ## GPUs

        `permanent(A; backend = MetalBackend())` (or `CUDABackend()`, …) runs the multi-modular Glynn series on the
        GPU through the KernelAbstractions extension (32-bit Montgomery arithmetic, one
        work-item per prime and block of Gray-code indices). It is exact for integer,
        Gaussian-integer and rational matrices. Floating-point inputs run on GPUs that have
        `Float64` (CUDA, not Metal), with a `Float64` Glynn kernel. The column "MatrixPermanents (Metal GPU)" above times it on the
        same inputs; the kernel is compiled once per matrix size, in the untimed warm-up
        call. On the 8-core M1 GPU it is about 1.9× faster than all eight CPU cores for wide
        integers (`BigInt`, where the CPU also uses multi-modular arithmetic). For 0/1
        matrices it is about 1.5× slower: there the CPU's split-word `Int128` kernel needs
        no modular reduction at all, while the GPU kernel is bound by integer-multiply
        throughput. The work is spread evenly over the GPU, so larger GPUs (16–40 cores)
        should be correspondingly faster.
        $(isempty(cinfo) ? "" : """

        The column "MatrixPermanents (CUDA GPU)" was measured on a different machine:
        $(cinfo["gpu"]) (CUDA.jl $(get(cinfo, "cuda_jl", "?")), Windows), with the
        same seeded inputs and `benchmark/cuda/run_cuda.jl`. The integer results are exact,
        and `benchmark/cuda/check_cuda.jl` agrees with the CPU in all 25 of its cases (dense,
        rectangular, rational, Gaussian-integer, block-diagonal, `:multiset` and
        floating point). At
        n = 28 it takes 3.4 s for `BigInt` entries, against 8.5 s on the M1 GPU and 15.9 s
        on the M1's eight CPU cores, and 0.10 s for 0/1 matrices, against 0.42 s and 0.28 s.
        Since the CPUs differ, compare it with the other columns only as an indication.

        For `Float64` and `ComplexF64` the same card is no faster than the 16 threads of its
        own CPU (an 8-core Ryzen 9 5900HX): at n = 26–30 the GPU runs at 0.6–1.2× the CPU's
        speed, with a relative difference from the CPU result of at most 6e-10. GeForce cards
        run `Float64` at 1/64 of their `Float32` rate; the float kernel pays on data-centre
        GPUs, which run it at half rate.
        """)
        ## Python packages

        * **thewalrus** `perm` (Numba), methods `"bbfg"` and `"ryser"`.
        * **qc-permanent** (`permanent` on PyPI, C++): `opt`, `glynn` and `ryser`.
        * **exqalibur** (Quandela; the C++ core of Perceval): `permanent_fl`,
          `permanent_cx` and `permanent_in`, with its default algorithm choice (Glynn on
          1–2 threads, Ryser otherwise), thread count set through
          `exqalibur.Config.compute_max_thread_count`. `permanent_in` refuses Glynn, so
          integers use `ptype = "ryser"`; it computes in `int64` and wraps silently on
          overflow, which shows as `✗` once the permanent exceeds 2⁶³. On this machine,
          8 threads (Ryser) are barely faster than 1 thread (Glynn) for real input and
          slower for complex input; only the integer path scales with threads.
        * **piquasso** (`piquasso._math.permanent.permanent`, C++): BB/FG (Glynn) with
          row and column multiplicities over an n-ary Gray code
          $(cite("Morse2024", "(Morse et al., *New J. Phys.* 26, 033033, 2024)")). It computes in `complex128`, so real and
          0/1 inputs are passed as complex. It runs in a Python process of its own:
          once it is imported, Numba can no longer compile functions in that interpreter,
          which breaks thewalrus.
        * **SymPy** `Matrix.per()`: exact, pure Python, integer inputs only.

        Inputs are converted to NumPy arrays (or a SymPy `Matrix`) once, outside the timed
        call. Two other Python packages were considered and left out: `permanent` 2.0.0
        (PyPI) has no Apple-silicon wheel and its source build fails, and quandelibc has
        been superseded by exqalibur.

        ## R

        No CRAN package provides a matrix permanent as such. The one function found that
        returns one is `ryser(A, return.permanent = TRUE)` in **expperm**
        (Powell, 2019), a pure-R Gray-code Ryser loop written to compute the *expected
        permutation matrix*. At every term it copies and rescales A to accumulate that
        n×n matrix, so it does O(n²) work per term against O(n) for a permanent-only Ryser.
        Its times (`†`) therefore overstate what a dedicated R implementation would take;
        they are included because they are what an R user gets today. (The package's
        Rcpp `ryser_cpp` does not return the permanent.) `benchmark/r/run_r.jl` writes
        each matrix to a text file (17 significant digits) and `benchmark/r/bench.R` times
        the call inside R with the same repetition policy, excluding R start-up and file
        reading. It computes in `double`, so 0/1 results are approximations; from
        n = 18 their relative error (2 × 10⁻¹⁰ to 5 × 10⁻⁸) fails the exactness check
        (`✗`). R has no exact big-integer matrices here, so `BigInt` is `n/a`.

        ## SUperman

        [SUperman](https://github.com/SU-HPC/superman) $(cite("Elbek2026", "(Elbek, Taşyaran, Uçar & Kaya, *Comput. Phys. Commun.* 321, 110027, 2026)")),
        MIT-licensed, is primarily a CUDA code. Its CPU
        mode, measured here, is an OpenMP Gray-code Ryser kernel with the Nijenhuis–Wilf
        half-row-sum shift (2^(n−1) terms), in `double` or `complex<double>` arithmetic; it has no exact integer mode, so `BigInt` is `n/a`
        and 0/1 results are floating point. It is a command-line program that reads a
        Matrix Market file, so `benchmark/superman/run_superman.jl` writes each matrix once
        (17 significant digits, which round-trips `Float64`). It records the time SUperman
        reports itself (`omp_get_wtime` around the computation), which excludes reading the
        file and starting the process. It is built from a pinned commit by
        `benchmark/superman/build.sh` (CPU only, no CUDA or MPI). SUperman officially
        supports Linux; here it is built with Homebrew GCC on macOS.

        $(repeated_section(cite))

        ## Not included

        * **Lundow & Markström** $(cite("LundowMarkstrom2022", "(*J. Comput. Phys.* 455, 110990, 2022)")), Fortran + OpenMP/MPI: the
          download page cited in the paper (`abel.math.umu.se/~klasm/PERM/`) returns 404,
          and no public copy of the code could be found.

        ## Reproducing

        ```
        benchmark/run_all.sh                       # n = 16:2:28, 120 s budget per call
        BENCH_NS=16:28 BENCH_MAX_SECONDS=600 benchmark/run_all.sh
        ```

        The script instantiates `benchmark/` (Julia: MatrixPermanents, Permanents.jl,
        BenchmarkTools, CairoMakie) and `benchmark/python/` (PythonCall + CondaPkg, with
        thewalrus, qc-permanent, exqalibur, piquasso and SymPy from conda-forge/PyPI),
        installs expperm into a private R library (needs `Rscript`), and builds
        SUperman's CPU mode (needs CMake and a GCC with OpenMP). It then runs the Julia,
        Python, piquasso, repeated-rows, R and SUperman benchmarks one after the other
        and regenerates this page.
        """)
    docs && println(io, """

        ## References

        ```@bibliography
        Pages = ["benchmarks.md"]
        Canonical = false
        ```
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
                         colorant"#ee7fac", colorant"#008a17", colorant"#6a4ce2", colorant"#ec4647"]),
    :dark => (surface = colorant"#191919", text = colorant"#efefef", text2 = colorant"#9c9c9c",
              grid = colorant"#333333",
              series = [colorant"#338ced", colorant"#e76624", colorant"#00a888", colorant"#d28e05",
                        colorant"#e24d8b", colorant"#0aac23", colorant"#9887ef", colorant"#eb6263"]),
)
const MARKERS = [:circle, :rect, :diamond, :utriangle, :dtriangle, :pentagon, :star5, :hexagon]

# Series: MatrixPermanents (all threads, 1 thread), then for each other library its
# fastest *correct* function at each n, so no library is shown worse than it is.
const SERIES = [
    ("MatrixPermanents ($nthreads threads)", [c for c in columns if c[2] == "MatrixPermanents" && c[4] == nthreads]),
    ("MatrixPermanents (1 thread)", [c for c in columns if c[2] == "MatrixPermanents" && c[4] == 1]),
    ("Permanents.jl (best of ryser, fast_glynn_perm)", [c for c in columns if c[2] == "Permanents.jl"]),
    ("thewalrus (best of bbfg, ryser)", [c for c in columns if c[2] == "thewalrus"]),
    ("qc-permanent (best of opt, glynn, ryser)", [c for c in columns if c[2] == "qc-permanent"]),
    ("exqalibur (best of 1, $xqthreads threads)", [c for c in columns if c[2] == "exqalibur"]),
    ("piquasso", [c for c in columns if c[2] == "piquasso"]),
    ("SUperman cpu ($nthreads threads)", [c for c in columns if c[2] == "SUperman" && c[4] == nthreads]),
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
    Legend(fig[3, 1:2], elems, first.(plotted); orientation = :horizontal, nbanks = 3, tellheight = true)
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

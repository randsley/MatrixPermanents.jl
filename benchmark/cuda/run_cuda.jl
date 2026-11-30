# MatrixPermanents on an NVIDIA GPU (CUDA.jl), on the same seeded matrices as
# run_julia.jl. The accelerator path is exact multi-modular arithmetic, so only the
# exact kinds (Int01, BigInt) are run; floating-point permanents stay on the CPU
# (the float GPU kernel is not written yet; see dev/notes/gpu-floats.md).
#
#     julia --project=benchmark/cuda -e 'using Pkg; Pkg.instantiate()'
#     julia --project=benchmark/cuda benchmark/cuda/run_cuda.jl
#
# Environment: BENCH_NS, BENCH_MAX_SECONDS (as for the other runners).
# Writes benchmark/results/cuda.csv and benchmark/results/machine_cuda.toml.

using MatrixPermanents, CUDA

include(joinpath(@__DIR__, "..", "common.jl"))

const RESULTS = joinpath(@__DIR__, "..", "results")
mkpath(RESULTS)

dev = CUDA.device()
info = machine_info()
delete!(info, "julia_threads")
info["gpu"] = CUDA.name(dev)
info["cuda_jl"] = string(pkgversion(CUDA))
write_info(joinpath(RESULTS, "machine_cuda.toml"), info)
println("Machine: ", info)

const BE = CUDABackend()
io = open_csv(joinpath(RESULTS, "cuda.csv"))
for kind in bench_kinds()
    println("\n== $kind ==")
    if !(kind in ("Int01", "BigInt"))
        for n in bench_ns()
            write_row(io, "MatrixPermanents", "cuda", kind, n, 0, nothing, "unsupported", NaN)
        end
        continue
    end
    last = nothing
    for n in bench_ns()
        A = test_matrix(kind, n)
        ref = permanent(BigInt, A)
        pred = last === nothing ? 0.0 : predict(last[1], last[2], n)
        # The first call compiles the kernel for this n (and is not timed).
        t = run_case(io, "MatrixPermanents", "cuda", kind, n, 0,
                     () -> permanent(BigInt, A; backend = BE), ref, pred)
        isfinite(t) && (last = (t, n))
    end
end
close(io)
println("\nwrote ", joinpath(RESULTS, "cuda.csv"))

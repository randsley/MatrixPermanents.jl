# Correctness check of the exact GPU path on an NVIDIA GPU (CUDA.jl). Every result is
# compared with the CPU result, which is exact and independent of the device code.
#
#     julia --project=benchmark/cuda -e 'using Pkg; Pkg.instantiate()'
#     julia --project=benchmark/cuda benchmark/cuda/check_cuda.jl
#
# Prints one line per case and a final PASS/FAIL count; exits with status 1 on failure.

using MatrixPermanents, CUDA, Random, Printf

CUDA.functional() || error("CUDA.jl reports no functional GPU; see CUDA.versioninfo()")
CUDA.versioninfo()
println("\nDevice: ", CUDA.name(CUDA.device()), "\n")

const BE = CUDABackend()
rng = Xoshiro(2026)
fails = 0
total = 0

function check(label, A; method = :auto, T = nothing)
    global fails, total
    total += 1
    cpu = T === nothing ? permanent(A; method = method === :auto ? :auto : method) : permanent(T, A)
    gpu, t = try
        T === nothing ? (permanent(A; backend = BE, method), 0.0) : (permanent(T, A; backend = BE, method), 0.0)
    catch e
        fails += 1
        println(rpad(label, 52), "ERROR  ", sprint(showerror, e)[1:min(end, 200)])
        return
    end
    t = @elapsed (T === nothing ? permanent(A; backend = BE, method) : permanent(T, A; backend = BE, method))
    ok = gpu == cpu && typeof(gpu) == typeof(cpu)
    ok || (fails += 1)
    println(rpad(label, 52), ok ? "ok    " : "FAIL  ", @sprintf("%9.4f s", t),
            ok ? "" : "   gpu = $gpu, cpu = $cpu")
end

# Dense Glynn, multi-modular (several prime counts).
for n in (17, 20, 24)
    check("0/1, n = $n (BigInt result)", rand(rng, 0:1, n, n); T = BigInt)
    check("±2^62 entries, n = $n", big.(rand(rng, -(2^62):2^62, n, n)))
end
check("J_20 = 20!", ones(Int, 20, 20); T = BigInt)
check("rectangular 18×22 Int", rand(rng, -9:9, 18, 22); T = BigInt)
check("rational 18×18", rand(rng, -5:5, 18, 18) .// rand(rng, 1:7, 18, 18); T = Rational{BigInt})
check("Gaussian integers 18×18", complex.(rand(rng, -9:9, 18, 18), rand(rng, -9:9, 18, 18)); T = Complex{BigInt})

# Block decomposition: two 20×20 blocks, rows and columns shuffled.
let B = zeros(Int, 40, 40)
    B[1:20, 1:20] .= rand(rng, -99:99, 20, 20)
    B[21:40, 21:40] .= rand(rng, -99:99, 20, 20)
    check("block diagonal 2×20, shuffled", B[randperm(rng, 40), randperm(rng, 40)]; T = BigInt)
end

# :multiset (repeated columns), chosen by :auto and forced.
let R = big.(rand(rng, -(2^40):2^40, 30, 15))
    A = R[:, repeat(1:15, inner = 2)]
    check("15 classes ×2, n = 30, ±2^40 (:auto)", A)
    check("15 classes ×2, n = 30, ±2^40 (:multiset)", A; method = :multiset)
end
check("J_50 = 50! (:multiset)", ones(Int, 50, 50); method = :multiset, T = BigInt)

println("\n", fails == 0 ? "PASS" : "FAIL", ": $(total - fails)/$total cases agree with the CPU")
exit(fails == 0 ? 0 : 1)

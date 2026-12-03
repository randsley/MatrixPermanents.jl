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

# Floating point (Float64 on the device): compared with the CPU's Float64 result, which
# differs only by rounding (different block sums), and for n ≤ 12 with BigFloat.
function checkf(label, A; method = :auto, rtol = 1e-10)
    global fails, total
    total += 1
    cpu = permanent(A)
    gpu = try
        permanent(A; backend = BE, method)
    catch e
        fails += 1
        println(rpad(label, 52), "ERROR  ", sprint(showerror, e)[1:min(end, 200)])
        return
    end
    t = @elapsed permanent(A; backend = BE, method)
    ref = size(A, 2) <= 12 ? permanent(big.(A)) : cpu
    err = Float64(abs(gpu - ref) / abs(ref))
    ok = err <= rtol && typeof(gpu) == typeof(cpu)
    ok || (fails += 1)
    println(rpad(label, 52), ok ? "ok    " : "FAIL  ", @sprintf("%9.4f s   rel %.1e", t, err))
end
checkf("Float64 12×12 vs BigFloat", randn(rng, 12, 12); rtol = 1e-12)
checkf("ComplexF64 11×12 vs BigFloat", randn(rng, ComplexF64, 11, 12); rtol = 1e-12)
for n in (20, 24, 26)
    checkf("Float64, n = $n", randn(rng, n, n) ./ sqrt(n))
    checkf("ComplexF64, n = $n", randn(rng, ComplexF64, n, n) ./ sqrt(n))
end
checkf("Float64 rectangular 18×24", randn(rng, 18, 24))
checkf("Float64, n = 22 (:ryser)", randn(rng, 22, 22); method = :ryser)
checkf("Float32 input, n = 20", randn(rng, Float32, 20, 20); rtol = 1e-5)

println("\n", fails == 0 ? "PASS" : "FAIL", ": $(total - fails)/$total cases agree with the CPU")
exit(fails == 0 ? 0 : 1)

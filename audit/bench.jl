using Permanents, BenchmarkTools, Random, Printf
Random.seed!(42)
println("| n | eltype | function | min time | allocs | memory |")
println("|---|---|---|---|---|---|")
for T in (Float64, ComplexF64), n in (20, 22, 24)
    A = randn(T, n, n) ./ sqrt(n)
    for (name, f) in (("ryser", ryser), ("fast_glynn_perm", fast_glynn_perm))
        f(A[1:4,1:4])
        b = @benchmark $f($A) samples=(n <= 20 ? 5 : 3) evals=1 seconds=60
        t = minimum(b).time / 1e9
        @printf("| %d | %s | %s | %.3f s | %d | %s |\n", n, T, name, t, b.allocs, BenchmarkTools.prettymemory(b.memory))
        flush(stdout)
    end
end

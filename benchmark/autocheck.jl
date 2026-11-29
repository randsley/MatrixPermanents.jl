# Checks that `method = :auto` picks (close to) the fastest method across element types and
# shapes. Prints auto/best ratios.   julia --project=benchmark benchmark/autocheck.jl

using MatrixPermanents, BenchmarkTools, Random, Printf
Random.seed!(2)
t(A, m) = minimum(@benchmark(permanent($A; method=$m, threads=false), samples=30, evals=3, seconds=2)).time
worst = Dict{String,Float64}()
for (lbl, gen, ks) in (("Float64 sq", k->randn(k,k), 2:12), ("Int sq", k->rand(-3:3,k,k), 2:12), ("Int01 sq", k->rand(0:1,k,k), 2:12),
                       ("ComplexF64 sq", k->randn(ComplexF64,k,k), 2:12),
                       ("Float64 3×(k+4)", k->randn(3,k+4), 2:12), ("Float64 k×2k", k->randn(k,2k), 2:8), ("Int (k-2)×k", k->rand(-3:3,k-1,k), 3:12),
                       ("Float64 6×(k+6)", k->randn(6,k+6), 2:12))
  println(lbl)
  for k in ks
    A = gen(k); ts = [t(A, m) for m in (:naive, :ryser, :glynn, :auto)]
    r = ts[4]/minimum(ts[1:3]); worst[lbl] = max(get(worst, lbl, 0.0), r)
    @printf("  %2d×%-2d naive=%9.0f ryser=%9.0f glynn=%9.0f auto=%9.0f ns  auto/best=%.2f\n", size(A)..., ts..., r)
  end
end
println(worst)

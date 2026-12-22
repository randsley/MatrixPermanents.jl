# Reproduces the table in dev/notes/bgq-loop-hafnian.md:
#   julia --project=. dev/notes/bgq-loop-hafnian.jl
function bf(A, loops)
    n = size(A, 1)
    rec(rem) = begin
        isempty(rem) && return one(eltype(A))
        i = rem[1]; rest = rem[2:end]
        s = zero(eltype(A))
        loops && (s += A[i, i] * rec(rest))
        for (k, j) in enumerate(rest)
            s += A[i, j] * rec([rest[1:k-1]; rest[k+1:end]])
        end
        s
    end
    rec(collect(1:n))
end

# Loop hafnian by eqs. (3.25)-(3.26) of Björklund-Gupt-Quesada, with the loop term
# as printed, v (XB)^(k-1) vᵀ, and as implemented, v B^(k-1) X vᵀ. Rational arithmetic.
using Random
function lhaf_bgq(A, printed::Bool)
    n = size(A, 1); N = n ÷ 2; total = 0 // 1
    for z in 0:(1 << N) - 1
        idx = Int[]; for i in 0:N-1; (z >> i) & 1 == 1 && push!(idx, 2i + 1, 2i + 2); end
        m = length(idx); m == 0 && continue
        X = zeros(Rational{Int}, m, m); for a in 1:2:m; X[a, a+1] = X[a+1, a] = 1; end
        AZ = Rational{Int}.(A[idx, idx]); B = X * AZ; v = [AZ[i, i] for i in 1:m]'
        h = [tr_(B^k) // (2k) + (printed ? (v * (X * B)^(k-1) * v')[1] : (v * B^(k-1) * X * v')[1]) // 2 for k in 1:N]
        e = zeros(Rational{Int}, N + 1); e[1] = 1
        for mm in 1:N; e[mm+1] = sum(k * h[k] * e[mm-k+1] for k in 1:mm) // mm; end
        total += iseven(N - count_ones(z)) ? e[N+1] : -e[N+1]
    end
    total
end
tr_(M) = sum(M[i, i] for i in 1:size(M, 1))
rng = Xoshiro(7)
println("diag(2,1): printed ", lhaf_bgq([2 0; 0 1], true), ", implemented ", lhaf_bgq([2 0; 0 1], false), ", brute force ", bf([2 0; 0 1], true))
for (name, A) in (("all-ones n=6", ones(Int, 6, 6)),
                  ("random off-diagonal, unit diagonal, n=6", (X = rand(rng, -3:3, 6, 6); X = X + X'; for i in 1:6; X[i,i] = 1; end; X)),
                  ("diagonal constant on each pair, n=6", (X = rand(rng, -3:3, 6, 6); X = X + X'; d = rand(rng, -3:3, 3); for i in 1:6; X[i,i] = d[cld(i,2)]; end; X)),
                  ("random symmetric, n=6", (X = rand(rng, -3:3, 6, 6); X + X')),
                  ("random symmetric, n=8", (X = rand(rng, -3:3, 8, 8); X + X')))
    println(rpad(name, 42), " printed ", lhaf_bgq(A, true), "  implemented ", lhaf_bgq(A, false), "  brute force ", bf(A, true))
end

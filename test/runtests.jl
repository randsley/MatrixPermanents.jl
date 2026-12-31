using MatrixPermanents
using Test
using Random
using SparseArrays: SparseMatrixCSC, sparse, spdiagm, nnz
using LinearAlgebra: Diagonal, I, det, diag, diagind, transpose
using Aqua
using JET

const MP = MatrixPermanents
const METHODS = (:naive, :ryser, :glynn, :multiset, :multiset_dp, :frontier, :treewidth, :auto)

# Independent reference: sum over injective maps by plain recursion, in BigInt/BigFloat.
function ref_perm(A::AbstractMatrix)
    m, n = size(A)
    m > n && return ref_perm(permutedims(A))
    m == 0 && return one(eltype(A))
    n <= 127 || throw(ArgumentError("ref_perm tracks used columns in a UInt128 mask"))
    bit(j) = UInt128(1) << j
    rec(i, used) = i > m ? one(eltype(A)) :
        sum((A[i, j] * rec(i + 1, used | bit(j)) for j in 1:n if used & bit(j) == 0); init = zero(eltype(A)))
    return rec(1, UInt128(0))
end

fibonacci(n) = (a = big(0); b = big(1); for _ in 1:n; a, b = b, a + b; end; a)
banded(rng, n, w, gen) = [abs(i - j) <= w ? gen(rng) : zero(gen(rng)) for i in 1:n, j in 1:n]

fourier(n) = [cispi(2 * j * k / n) for j in 0:(n - 1), k in 0:(n - 1)]
lucas(n) = n == 0 ? 2 : n == 1 ? 1 : (a = 2; b = 1; for _ in 2:n; a, b = b, a + b; end; b)
derangements(n) = n == 0 ? 1 : n == 1 ? 0 : (a = 1; b = 0; for k in 2:n; a, b = b, (k - 1) * (a + b); end; b)

# A commutative ring in which 2 is not invertible: ℤ/8ℤ.
struct Z8 <: Number
    x::UInt8
    Z8(x::Integer) = new(UInt8(mod(x, 8)))
end
Base.:+(a::Z8, b::Z8) = Z8(Int(a.x) + Int(b.x))
Base.:-(a::Z8, b::Z8) = Z8(Int(a.x) - Int(b.x))
Base.:-(a::Z8) = Z8(-Int(a.x))
Base.:*(a::Z8, b::Z8) = Z8(Int(a.x) * Int(b.x))
Base.zero(::Type{Z8}) = Z8(0)
Base.one(::Type{Z8}) = Z8(1)
Base.iszero(a::Z8) = a.x == 0
Base.convert(::Type{Z8}, x::Integer) = Z8(x)

# The prime field GF(7), opted in to exact halving: x / d multiplies by d⁻¹.
struct GF7 <: Number
    x::Int
    GF7(x::Integer) = new(mod(x, 7))
end
Base.:+(a::GF7, b::GF7) = GF7(a.x + b.x)
Base.:-(a::GF7, b::GF7) = GF7(a.x - b.x)
Base.:-(a::GF7) = GF7(-a.x)
Base.:*(a::GF7, b::GF7) = GF7(a.x * b.x)
Base.:/(a::GF7, b::GF7) = a * GF7(invmod(b.x, 7))
Base.:/(a::GF7, d::Integer) = a / GF7(d)
Base.zero(::Type{GF7}) = GF7(0)
Base.one(::Type{GF7}) = GF7(1)
Base.iszero(a::GF7) = a.x == 0
Base.convert(::Type{GF7}, x::Integer) = GF7(x)
MatrixPermanents.exact_halving(::Type{GF7}) = true

# The max-plus semiring (no subtraction): the permanent is the best assignment's score.
struct MaxPlus <: Number
    x::Float64
end
Base.:+(a::MaxPlus, b::MaxPlus) = MaxPlus(max(a.x, b.x))
Base.:*(a::MaxPlus, b::MaxPlus) = MaxPlus(a.x + b.x)
Base.zero(::Type{MaxPlus}) = MaxPlus(-Inf)
Base.one(::Type{MaxPlus}) = MaxPlus(0.0)
Base.iszero(a::MaxPlus) = a.x == -Inf

# Bytes allocated by f(args...), after a warm-up call. The call goes through this
# function so that the arguments have concrete types: on Julia 1.10, `@allocated` of a
# call on test-set locals whose type changes within the set counts their boxing.
function allocs(f::F, args::Vararg{Any, N}) where {F, N}
    f(args...)
    return @allocated f(args...)
end

@testset "MatrixPermanents.jl" begin

@testset "small cases and conventions" begin
    @test permanent(zeros(Int, 0, 0)) === 1
    @test permanent(zeros(0, 0)) === 1.0
    @test permanent(zeros(Int, 0, 3)) === 1
    @test permanent(zeros(Int, 3, 0)) === 1
    @test permanent(fill(7, 1, 1)) === 7
    @test permanent(fill(2.5, 1, 1)) === 2.5
    @test permanent([1 2; 3 4]) === 10
    @test permanent([1 2 3; 4 5 6]) === 58                 # 1·5+1·6+2·4+2·6+3·4+3·5
    @test permanent([1 2 3; 4 5 6]') === 58                # m > n: per(Aᵀ)
    @test permanent(reshape(1:6, 1, 6)) === 21             # 1×n: sum of entries
    @test permanent(zeros(Int, 5, 5)) === 0
    for meth in (:naive, :ryser, :glynn)
        @test permanent(fill(7, 1, 1); method = meth) === 7
        @test permanent([1 2 3; 4 5 6]; method = meth) === 58
        @test permanent([3 1; 1 3]; method = meth) === 10
    end
end

@testset "result types" begin
    @test permanent(rand(Bool, 4, 4)) isa Int
    @test permanent(rand(Int8.(-3:3), 4, 4)) isa Int
    @test permanent(rand(UInt8.(0:3), 4, 4)) isa Int
    @test permanent(rand(UInt64.(0:3), 4, 4)) isa UInt64
    @test permanent(rand(Int128.(-3:3), 4, 4)) isa Int128
    @test permanent(rand(big.(-3:3), 4, 4)) isa BigInt
    @test permanent(rand(-3:3, 4, 4) .// 2) isa Rational{Int}
    @test permanent(big.(rand(-3:3, 4, 4)) .// 2) isa Rational{BigInt}
    @test permanent(Complex.(rand(-3:3, 4, 4), rand(-3:3, 4, 4))) isa Complex{Int}
    @test permanent(randn(Float32, 4, 4)) isa Float32
    @test permanent(randn(Float16, 4, 4)) isa Float16
    @test permanent(randn(ComplexF32, 4, 4)) isa ComplexF32
    @test permanent(big.(randn(4, 4))) isa BigFloat
    @test permanent(Any[1 2; 3 4]) === 10
    @test permanent(Real[1 2.0; 3 4]) === 10.0
    @test permanent(fill(π, 2, 2)) ≈ 2π^2
    @test permanent(BigInt, [1 2; 3 4]) isa BigInt
    @test permanent(Float64, [1 2; 3 4]) === 10.0
end

@testset "agreement with brute force, n ≤ 8 ($T)" for T in (Int, BigInt, Rational{Int}, Float64, ComplexF64)
    rng = MersenneTwister(20261129)
    gen(m, n) = T <: Integer ? T.(rand(rng, -4:4, m, n)) :
                T <: Rational ? rand(rng, -4:4, m, n) .// rand(rng, 1:5, m, n) :
                randn(rng, T, m, n)
    for n in 1:8, m in 1:n, rep in 1:2
        A = gen(m, n)
        exact = ref_perm(T <: AbstractFloat || T <: Complex ? big.(A) : (T <: Integer ? big.(A) : Rational{BigInt}.(A)))
        methods = T <: Union{Integer, Rational} ? (METHODS..., :dft) : METHODS
        for meth in methods, B in (A, permutedims(A))
            p = permanent(B; method = meth)
            if T <: Union{Integer, Rational}
                @test p == exact
                @test typeof(p) == MP._result_type(T)
            else
                @test isapprox(p, exact; rtol = 1e-10, atol = 1e-12 * max(1, Float64(abs(exact))))
            end
        end
    end
end

@testset "exact integer accumulator tiers" begin
    rng = MersenneTwister(7)
    cases = (
        rand(rng, 0:1, 12, 12),                     # Int64 tier
        rand(rng, 0:1, 22, 22),                     # Int128 split-word (lanes) tier
        rand(rng, -2^40:2^40, 6, 6),                # Int128 plain tier (lanes infeasible)
        rand(rng, big(2)^70:big(2)^71, 5, 5),       # wide tier (multi-modular + CRT)
        rand(rng, -9:9, 5, 9),                      # rectangular
        Complex.(rand(rng, -5:5, 6, 6), rand(rng, -5:5, 6, 6)),   # Gaussian integers
    )
    for A in cases
        exact = size(A, 2) <= 9 ? ref_perm(big.(A)) : permanent(big.(A); method = :ryser)
        for meth in METHODS
            (meth === :naive && size(A, 2) > 9) && continue
            @test permanent(big.(A); method = meth) == exact
        end
    end
    # Unsigned entries ≥ 2^63 reduce correctly modulo 2^64.
    U = rand(rng, UInt64(2)^63:UInt64(2)^63 + 100, 3, 3)
    @test permanent(BigInt, U) == ref_perm(big.(U))
end

@testset "multi-modular arithmetic and CRT" begin
    ps = MP.MOD_PRIMES
    @test length(unique(ps)) == length(ps)
    @test all(p -> 2^30 < p < 2^31 && p % 4 == 1, ps)
    @test all(p -> MP._isprime_u32(UInt64(p)), ps[1:50])
    @test all(p -> all(d -> p % d != 0, 3:2:46341), ps[1:5])       # trial division to √(2^31)
    @test !MP._isprime_u32(UInt64(3215031751))                       # strong pseudoprime to 2, 3, 5, 7
    for p in ps[1:20]
        @test p * MP._neg_inv32(p) == typemax(UInt32)                # p · (-p⁻¹) ≡ -1 (mod 2^32)
        ι = MP._sqrt_minus_one(p)
        @test widemul(ι, ι) % p == p - 1
    end
    rng = MersenneTwister(11)
    for p in ps[1:4], _ in 1:1000
        a, b = rand(rng, UInt32(0):(p - one(p))), rand(rng, UInt32(0):(p - one(p)))
        q = MP._neg_inv32(p)
        am, bm = MP._to_mont(Int64(a), p), MP._to_mont(Int64(b), p)
        @test MP._from_mont(MP._mulm(am, bm, p, q), p, q) == widemul(a, b) % p
        @test MP._addm(a, b, p) == (UInt64(a) + b) % p
        @test MP._subm(a, b, p) == mod(Int64(a) - Int64(b), Int64(p))
    end
    # CRT in the symmetric range, including values near ±M/2.
    P = Int64.(ps[1:3]); M = prod(big.(P))
    for x in (big(0), big(-1), M ÷ 2, -(M ÷ 2) + 1, rand(rng, -(M ÷ 2):(M ÷ 2)))
        @test MP._crt([Int64(mod(x, p)) for p in P], P) == x
    end
    # Modular kernel against the GMP kernel, both formulas, square, rectangular, Gaussian.
    for (m, n) in ((1, 1), (2, 2), (7, 7), (11, 11), (4, 9), (9, 13)), gauss in (false, true)
        A = gauss ? Complex{BigInt}.(complex.(rand(rng, -big(2)^80:big(2)^80, m, n), rand(rng, -9:9, m, n))) :
                    rand(rng, -big(2)^200:big(2)^200, m, n)
        K = MP._mod_prime_count(MP._log2_magnitude_bound(A))
        @test K % 4 == 0
        ref = MP._run_exact(eltype(A), A, :ryser, 0, false)
        for alg in (:ryser, :glynn)
            @test MP._run_modular(A, alg, K, false) == ref
            @test MP._run_modular(A, alg, K, true) == ref
        end
    end
    # Signs: J_n − 2I has permanents of both signs; entries far beyond Float64.
    for n in 1:9
        A = big.(ones(Int, n, n)) .- 2 .* big.(Matrix{Int}(I, n, n))
        @test permanent(A) == ref_perm(A)
    end
    H = rand(rng, -big(2)^1500:big(2)^1500, 6, 6)
    @test isfinite(MP._log2_magnitude_bound(H)) && MP._magnitude_bound(H) == Inf
    @test permanent(H) == ref_perm(H)
end

@testset "DFT method (Fonollosa)" begin
    rng = MersenneTwister(13)
    for n in 1:9, m in 1:n
        A = rand(rng, -50:50, m, n)
        @test permanent(A; method = :dft) == ref_perm(big.(A))
        G = Complex.(rand(rng, -5:5, m, n), rand(rng, -5:5, m, n))
        @test permanent(G; method = :dft) == ref_perm(Complex{BigInt}.(G))
    end
    A = rand(rng, 0:1, 18, 18)
    @test permanent(A; method = :dft) == permanent(A; method = :glynn)
    @test permanent(A; method = :dft, threads = false) == permanent(A; method = :dft)
    W = rand(rng, -big(2)^62:big(2)^62, 12, 16)
    @test permanent(W; method = :dft) == permanent(W; method = :ryser)
    @test permanent([1//2 1//3; 1//5 1//7]; method = :dft) == 29 // 210
    @test_throws ArgumentError permanent(randn(4, 4); method = :dft)
    @test_throws ArgumentError permanent(ones(Int, 30, 30); method = :dft)   # no p ≡ 1 mod 2^30 in range
end

@testset "structure-aware methods" begin
    rng = MersenneTwister(11)
    @testset "random patterns, all paths" begin
        for _ in 1:150
            m = rand(rng, 1:7); n = rand(rng, m:8)
            base = rand(rng, -2:2, m, rand(rng, 1:n))
            A = base[:, rand(rng, 1:size(base, 2), n)]          # repeated columns
            m == n && rand(rng, Bool) && (A = permutedims(A))   # or repeated rows
            rand(rng, Bool) && (A .*= rand(rng, 0:1, m, n))     # sparsity
            r = ref_perm(big.(A))
            for meth in (:multiset, :multiset_dp, :frontier, :treewidth, :auto)
                @test permanent(BigInt, A; method = meth) == r
                @test permanent(Complex.(A, A); method = meth) == r * (1 + im)^m
                @test permanent(A .// 3; method = meth) == r // 3^m
                @test permanent(Float64.(A); method = meth) ≈ r atol = 1e-9
            end
        end
    end
    @testset "repeated columns and rows (:multiset)" begin
        # J_n: one class of n equal columns, n + 1 terms, every tier.
        for n in (5, 20, 21, 34, 40, 60)
            @test permanent(BigInt, ones(Int, n, n); method = :multiset) == factorial(big(n))
        end
        @test MP._select_exact(:auto, ones(Int, 40, 40), Inf, nothing)[1] === :multiset
        @test permanent(BigInt, ones(Int, 60, 60)) == factorial(big(60))   # auto, 61 terms
        # Gaussian-integer and rectangular classes against dense Ryser.
        C = rand(rng, -3:3, 18, 6)
        A = C[:, repeat(1:6, inner = 3)]
        @test permanent(A; method = :multiset) == permanent(A; method = :ryser)
        @test permanent(permutedims(A); method = :multiset) == permanent(A; method = :ryser)
        G = Complex.(A, C[:, repeat(1:6, outer = 3)])
        @test permanent(G; method = :multiset) == permanent(G; method = :glynn)
        W = rand(rng, -3:3, 7, 4)[:, rand(rng, 1:4, 15)]                  # 7×15, m < n
        @test permanent(W; method = :multiset) == permanent(W; method = :ryser)
        # Beyond 128 bits: the multi-modular series (several blocks, any thread count),
        # chosen by :auto, against the dense multi-modular Glynn series.
        Cw = big.(rand(rng, -2^60:2^60, 20, 10))
        Aw = Cw[:, repeat(1:10, inner = 2)]
        lBw = MP._log2_magnitude_bound(Aw)
        Kw = MP._mod_prime_count(lBw)
        @test MP._select_exact(:auto, Aw, exp2(lBw), Kw) == (:multiset, 0, 0)
        @test MP._multiset_layout(fill(2, 10))[2] > 1
        refw = permanent(Aw; method = :glynn)
        @test MP._run_modular_multiset(Aw, Kw, false) == refw
        @test MP._run_modular_multiset(Aw, Kw, true) == refw
        @test permanent(Aw) == refw
        @test permanent(permutedims(Aw); method = :multiset) == refw
        @test permanent(Aw .// 7; method = :multiset) == refw // big(7)^20
        Gw = Complex.(Aw, Cw[:, repeat(1:10, outer = 2)])
        @test permanent(Gw; method = :multiset) == permanent(Gw; method = :glynn)
        Rw = big.(rand(rng, -2^50:2^50, 6, 3))[:, rand(rng, 1:3, 11)]    # 6×11, zero-weight tail
        @test permanent(Rw; method = :multiset) == permanent(Rw; method = :ryser)
        Uw = big.(rand(rng, -2^40:2^40, 9, 9))[:, [1, 1, 1, 1, 2, 2, 3, 4, 5]]   # μ = 1,1,1,2,4
        @test permanent(Uw; method = :multiset) == permanent(Uw; method = :ryser)
        # Float: accuracy and thread-count invariance (enough terms for several blocks).
        F = randn(rng, 24, 12)[:, repeat(1:12, inner = 2)]
        @test permanent(F; method = :multiset) ≈ permanent(F; method = :glynn) rtol = 1e-10
        @test permanent(F; method = :multiset, threads = true) === permanent(F; method = :multiset, threads = false)
        @test MP._select_field(:auto, F, true, Float64) === :multiset_dp   # floats: the DP when it fits
        @test MP._select_field(:auto, round.(Int, 9 .* F), false, Int) === :multiset
    end
    @testset "repeated columns without cancellation (:multiset_dp)" begin
        rng = Xoshiro(41)
        # Exact in every ring tier: wrapping Int64, BigInt beyond 128 bits, rationals,
        # Gaussian integers; square, rectangular and repeated rows.
        @test permanent(BigInt, ones(Int, 60, 60); method = :multiset_dp) == factorial(big(60))
        A = rand(rng, -3:3, 8, 4)[:, [1, 1, 2, 3, 3, 3, 4, 4]]
        @test permanent(A; method = :multiset_dp) == permanent(A; method = :naive)
        @test permanent(permutedims(A); method = :multiset_dp) == permanent(A; method = :naive)
        R = rand(rng, -3:3, 5, 3)[:, [1, 2, 2, 3, 3, 3, 1, 2, 3]]
        @test permanent(R; method = :multiset_dp) == permanent(R; method = :naive)
        @test permanent(permutedims(R); method = :multiset_dp) == permanent(R; method = :naive)
        W = big(2)^70 .* rand(rng, 1:9, 12, 3)[:, repeat(1:3, inner = 4)]
        @test permanent(W; method = :multiset_dp) == permanent(W; method = :ryser)
        @test permanent(A .// 5; method = :multiset_dp) == permanent(A; method = :naive) // 5^8
        G = complex.(A, rand(rng, -2:2, 8, 8)[:, [1, 1, 2, 3, 3, 3, 4, 4]])
        @test permanent(G; method = :multiset_dp) == permanent(G; method = :naive)
        @test permanent(zeros(Int, 3, 0); method = :multiset_dp) == 1
        # Floating point: the Bapat–Beg matrices of order statistics (two classes of n/2
        # columns F and 1 - F, entries scaled by c so that per = P(exactly n/2 of n
        # events)). The alternating series lose every digit here; the DP keeps ~1e-14.
        # Reference: the Poisson-binomial recursion in BigFloat.
        for n in (40, 100, 200)
            p = [1 - exp(-l * 0.6) for l in range(0.5, 3.0; length = n)]
            i = n ÷ 2
            q = zeros(BigFloat, n + 1); q[1] = 1
            for pk in big.(p), j in n:-1:0
                q[j + 1] = q[j + 1] * (1 - pk) + (j > 0 ? q[j] * pk : 0)
            end
            c = exp(-(sum(log, 1:i) + sum(log, 1:(n - i))) / n)
            M = c .* hcat(repeat(p, 1, i), repeat(1 .- p, 1, n - i))
            @test MP._select_field(:auto, M, true, Float64) === :multiset_dp
            @test permanent(M) ≈ q[i + 1] rtol = 1e-12
            @test permanent(M; method = :multiset_dp) === permanent(M)
            @test permanent(Float32.(M)) ≈ Float32(q[i + 1]) rtol = 1e-5
            if n == 40                         # BigFloat, unscaled: per = i!(n-i)!·P
                Mb = hcat(repeat(big.(p), 1, i), repeat(1 .- big.(p), 1, n - i))
                @test permanent(Mb; method = :multiset_dp) ≈
                      q[i + 1] * factorial(big(i)) * factorial(big(n - i)) rtol = 1e-60
            end
        end
        # :auto uses the DP for signed and complex floats with repeats too, keeps dense
        # Glynn without repeats and the multiset series for exact types, and declines
        # the DP beyond MULTISET_DP_AUTO_STATES states.
        @test MP._select_field(:auto, randn(rng, 30, 6)[:, repeat(1:6, inner = 5)], true, Float64) === :multiset_dp
        @test MP._select_field(:auto, randn(rng, ComplexF64, 30, 6)[:, repeat(1:6, inner = 5)], true, ComplexF64) === :multiset_dp
        @test MP._select_field(:auto, rand(rng, 24, 24), true, Float64) === :glynn
        @test MP._select_field(:auto, (rand(rng, -9:9, 30, 6) .// 1)[:, repeat(1:6, inner = 5)], true, Rational{Int}) === :multiset
        @test MP._multiset_dp_cost(rand(rng, 44, 22)[:, repeat(1:22, inner = 2)]) == Inf
        @test isnan(permanent(fill(NaN, 24, 24)))
        # Complex all-ones: the alternating multiset series cancelled catastrophically
        # (220 % off at n = 100, NaN at n = 160) before :auto chose the DP for it.
        for n in (100, 160)
            @test permanent(ones(ComplexF64, n, n)) ≈ factorial(big(n)) rtol = 1e-14
        end
        @test permanent(fill(1.0 + 1.0im, 120, 120)) ≈ factorial(big(120)) * (1 + im)^120 rtol = 1e-14
        @test logpermanent(ones(ComplexF64, 200, 200))[1] ≈ sum(log, 1:200) rtol = 1e-14
        # Signed and complex with repeated columns: against a 256-bit reference.
        for T in (Float64, ComplexF64)
            A = randn(rng, T, 26, 4)[:, rand(rng, 1:4, 26)]
            ref = permanent(Complex{BigFloat}.(A); method = :multiset_dp)
            @test abs(permanent(A) - ref) <= 1e-13 * abs(ref)
        end
        # The cost model's class sizes (hashes of nonzeros, then exact comparison) equal
        # the multiplicities of `_column_classes`, for columns and rows, with -0.0 and NaN.
        for _ in 1:300
            m = rand(rng, 1:9); n = rand(rng, 1:9)
            base = rand(rng, -1.0:1.0, m, rand(rng, 1:n))
            C = base[:, rand(rng, 1:size(base, 2), n)]
            rand(rng, Bool) && (C = C[rand(rng, 1:m, m), :])
            rand(rng, Bool) && (C[rand(rng, 1:length(C))] = -0.0)
            rand(rng) < 0.2 && (C[rand(rng, 1:length(C))] = NaN)
            @test MP._class_sizes(C, 2) == sort(MP._column_classes(C)[2])
            @test MP._class_sizes(C, 1) == sort(MP._column_classes(permutedims(C))[2])
        end
        @test MP._class_sizes([0.0 -0.0; 1.0 1.0], 2) == [1, 1]
        # Explicit limit (states counted before allocation).
        @test_throws ArgumentError permanent(rand(rng, 60, 30)[:, repeat(1:30, inner = 2)]; method = :multiset_dp)
    end
    @testset "banded and sparse (:frontier)" begin
        # Tridiagonal all-ones: per = F_{n+1}.
        for n in (1, 2, 3, 10, 50, 90)
            T = [abs(i - j) <= 1 ? 1 : 0 for i in 1:n, j in 1:n]
            @test permanent(BigInt, T; method = :frontier) == fibonacci(n + 1)
        end
        @test permanent(BigInt, [abs(i - j) <= 1 ? 1 : 0 for i in 1:90, j in 1:90]) == fibonacci(91)
        # Banded matrices against dense methods, exact and float, with rows and columns
        # permuted (the row-order heuristics must recover a narrow frontier or stay exact).
        for (n, w) in ((14, 2), (16, 3), (18, 4))
            B = banded(rng, n, w, r -> rand(r, -3:3))
            P = B[randperm(rng, n), randperm(rng, n)]
            ref = permanent(BigInt, B; method = :ryser)
            @test permanent(BigInt, B; method = :frontier) == ref
            @test permanent(BigInt, P; method = :frontier) == ref
            @test permanent(Float64.(P); method = :frontier) ≈ ref rtol = 1e-10
        end
        Bf = banded(rng, 22, 4, randn)
        @test permanent(Bf; method = :frontier) ≈ permanent(Bf; method = :glynn) rtol = 1e-10
        @test MP._select_field(:auto, Bf, true, Float64) === :frontier
        Bb = banded(rng, 200, 3, randn)                     # far beyond the dense limit
        @test isfinite(permanent(Bb))
        @test permanent(Bb) == permanent(Bb; method = :frontier)
        # Large shuffled bands: the Cuthill–McKee row orders recover the band from the
        # bipartite graph alone, whatever the row and column order.
        T90 = [abs(i - j) <= 1 ? 1 : 0 for i in 1:90, j in 1:90]
        @test permanent(BigInt, T90[randperm(rng, 90), randperm(rng, 90)]) == fibonacci(91)
        for (n, w) in ((120, 3), (200, 4))
            B = banded(rng, n, w, r -> rand(r, 1:3))
            P = B[randperm(rng, n), randperm(rng, n)]
            @test MP._frontier_plan(P).cost <= MP._frontier_plan(B).cost
            @test MP._select_exact(:auto, P, Inf, nothing)[1] === :frontier
            @test permanent(BigInt, P) == permanent(BigInt, B; method = :frontier)
        end
        # The order is a permutation of the rows, also with zero rows and several components.
        Z = zeros(Int, 9, 9); Z[1:3, 1:3] .= 1; Z[5:9, 4:8] .= 1
        @test sort(MP._cuthill_mckee_order(Z)) == 1:9
        @test sort(MP._cuthill_mckee_order(Z[:, 1:8][1:7, :])) == 1:7
        # The planner reads Aᵀ as the swapped nonzero lists: planning A and Aᵀ finds the
        # same cheapest cost (both orientations are tried for square matrices).
        for _ in 1:40
            n = rand(rng, 2:30)
            S = rand(rng, n, n) .* (rand(rng, n, n) .< rand(rng, (0.05, 0.15, 0.4)))
            @test MP._frontier_plan(S).cost == MP._frontier_plan(permutedims(S)).cost
        end
        # Rectangular sparse (unused closed columns are merged, not discarded).
        for _ in 1:30
            S = rand(rng, -2:2, 6, 11) .* (rand(rng, 6, 11) .< 0.4)
            @test permanent(S; method = :frontier) == ref_perm(big.(S))
        end
        # Parallel layers. Bandwidth 8 gives layers of up to binomial(17, 8) = 24310
        # states, above FRONTIER_PARALLEL_STATES. Exact results against dense Glynn;
        # floats bitwise independent of the thread count.
        Bp = banded(rng, 24, 8, r -> rand(r, -2:2))
        refp = permanent(BigInt, Bp; method = :glynn)
        @test permanent(BigInt, Bp; method = :frontier) == refp
        @test permanent(BigInt, Bp; method = :frontier, threads = false) == refp
        @test permanent(Bp .// 3; method = :frontier) == refp // big(3)^24
        Gp = big.(Complex.(Bp, Bp .* rand(rng, -1:1, 24, 24)))
        @test permanent(Gp; method = :frontier) == permanent(Gp; method = :glynn)
        Fp = banded(rng, 24, 8, randn)
        x1 = permanent(Fp; method = :frontier, threads = false)
        @test permanent(Fp; method = :frontier, threads = true) === x1
        @test x1 ≈ permanent(Fp; method = :glynn) rtol = 1e-9
        Rp = banded(rng, 22, 7, r -> rand(r, -2:2))[1:16, :]                   # 16×22
        @test permanent(BigInt, Rp; method = :frontier) == permanent(BigInt, Rp; method = :glynn)
        # Either path forced for every layer (including layers of one state): identical
        # exact results, and for floats bitwise thread-count invariance on each path.
        for A in (big.(Bp), big.(Rp), Gp)
            plan = MP._frontier_plan(A)
            B = plan.transpose ? permutedims(A) : A
            r0 = MP._frontier_dp(B, plan.order, false; parallel_states = typemax(Int))
            @test MP._frontier_dp(B, plan.order, false; parallel_states = 1) == r0
            @test MP._frontier_dp(B, plan.order, true; parallel_states = 1) == r0
        end
        planf = MP._frontier_plan(Fp)
        Bf2 = planf.transpose ? permutedims(Fp) : Fp
        y1 = MP._frontier_dp(Bf2, planf.order, false; parallel_states = 1)
        @test MP._frontier_dp(Bf2, planf.order, true; parallel_states = 1) === y1
        @test y1 ≈ x1 rtol = 1e-12
        # Accumulator tiers: Int128 (bound ≈ 2^78) and BigInt (bound ≈ 2^239 and beyond).
        B128 = banded(rng, 20, 2, r -> rand(r, 5:9))
        @test MP._select_exact(:frontier, B128, MP._magnitude_bound(B128), nothing)[3] == 128
        @test permanent(BigInt, B128; method = :frontier) == permanent(BigInt, B128; method = :ryser)
        Bw = banded(rng, 40, 3, r -> rand(r, 1:9))
        x = permanent(BigInt, Bw; method = :frontier)
        @test Float64(x) ≈ permanent(Float64.(Bw); method = :frontier) rtol = 1e-10
        @test permanent(BigInt, Bw .* big(2)^40; method = :frontier) == x * big(2)^1600
    end
    @testset "block decomposition" begin
        D = zeros(Int, 30, 30)
        blocks = [rand(rng, -3:3, 10, 10) for _ in 1:3]
        for b in 1:3
            D[10b-9:10b, 10b-9:10b] = blocks[b]
        end
        p = prod(permanent(BigInt, b) for b in blocks)
        q = randperm(rng, 30); r = randperm(rng, 30)
        @test permanent(BigInt, D) == p
        @test permanent(BigInt, D[q, r]) == p
        @test permanent(Float64.(D[q, r])) ≈ p rtol = 1e-10
        @test length(MP._components(D)) == 3
        # A component with more rows than columns forces zero; so does a zero row, even
        # when another block alone would overflow the result type.
        Z = zeros(Int, 25, 25); Z[1:24, 1:24] .= 1
        @test permanent(Z) === 0
        Y = zeros(Int, 26, 26); Y[1:21, 1:21] .= 1; Y[22:26, 22:25] .= 1; Y[22:26, 26] .= 0
        @test permanent(Y) === 0
        @test_throws OverflowError permanent(Matrix{Int}(I, 25, 25) + [i <= 21 && j <= 21 for i in 1:25, j in 1:25])
        E = zeros(Int, 25, 25); E[1:21, 1:21] .= 1; E[22:25, 22:25] .= 2
        @test permanent(BigInt, E) == factorial(big(21)) * 2^4 * 24
        @test_throws OverflowError permanent(E)
        # Rectangular: isolated columns are free.
        R = [1 1 0 0 0; 0 0 1 1 0]
        @test permanent(R) == 4
        # Reduced-precision block products are accumulated in Float64 and rounded once:
        # partial products outside the range of the input type do no harm, in any order.
        for (T, d) in ((Float32, [1f-30, 1f-30, 1f30, 1f30]),
                       (Float16, Float16[1e-4, 1e-4, 1e4, 1e4])), S in (T, Complex{T})
            for e in (d, reverse(d))
                A = Matrix{S}(Diagonal(e))
                p = permanent(A)
                @test p isa S
                @test p == S(prod(Float64.(e)))
                @test p ≈ 1 rtol = 8eps(T)     # four rounded entries
            end
        end
        F = zeros(Float32, 12, 12)
        for b in 1:3
            F[4b-3:4b, 4b-3:4b] = randn(rng, Float32, 4, 4)
        end
        @test permanent(F) === Float32(permanent(Float64.(F)))
        @test permanent(Matrix(Diagonal(fill(1f30, 4)))) === Inf32   # truly out of range
        # Float64: exponents are kept apart when a factor or partial product is out of range.
        for S in (Float64, ComplexF64), e in ([1e-200, 1e-200, 1e200, 1e200], [1e200, 1e200, 1e-200, 1e-200])
            @test permanent(Matrix{S}(Diagonal(e))) ≈ 1 rtol = 1e-14
        end
        blk(bs...) = cat(bs...; dims = (1, 2))
        # One block's permanent alone is out of range, in either direction and order.
        for k in (2, 6), (a, b) in ((-300, 300), (300, -300)), S in (Float64, ComplexF64)
            X, Y = 2 .+ randn(rng, S, k, k), 2 .+ randn(rng, S, k, k)
            M = blk(ldexp(1.0, 2a) .* X, ldexp(1.0, 2b) .* Y)
            @test permanent(M) ≈ permanent(X) * permanent(Y) rtol = 1e-11
        end
        # A block that underflows after range scaling too (1e300·1e-300 with every row's
        # largest entry in one column) is computed in BigFloat.
        X = [1e300 1e-300; 1e300 1e-300]
        @test permanent(blk(X, X)) ≈ 4 rtol = 1e-14
        @test MP._block_parts((_, _) -> 0.0, X, Float64, false)[2] != 0
        # True zeros, true overflow and underflow, non-finite entries.
        @test permanent(blk([1.0 1; 1 -1], fill(1e200, 2, 2))) === 0.0
        @test permanent(Matrix(Diagonal([1e200, 1e200]))) === Inf
        @test permanent(Matrix(Diagonal([-1e200, 1e200]))) === -Inf
        @test permanent(Matrix(Diagonal([1e-200, 1e-200]))) === 0.0
        @test isnan(permanent(Matrix(Diagonal([NaN, 1.0, 1.0]))))
    end
    @testset "fine Dulmage–Mendelsohn decomposition" begin
        rngd = Xoshiro(1958)
        # On some perfect matching of the nonzeros: per of the pattern without row i
        # and column j is positive (brute force).
        striu(k) = [i < j ? 1 : 0 for i in 1:k, j in 1:k]
        on_matching(P, i, j) = ref_perm(big.(P[setdiff(axes(P, 1), i), setdiff(axes(P, 2), j)])) > 0
        # Planted block-triangular structure under random row and column permutations:
        # dense diagonal blocks (fully indecomposable), sparse entries above them.
        for trial in 1:40
            sizes = rand(rngd, 1:4, rand(rngd, 2:5))
            n = sum(sizes)
            A = zeros(Int, n, n)
            stops = cumsum(sizes)
            starts = stops .- sizes .+ 1
            for (a, b) in zip(starts, stops)
                A[a:b, a:b] = rand(rngd, [-3:-1; 1:3], b - a + 1, b - a + 1)
                A[a:b, (b + 1):n] = [rand(rngd) < 0.3 ? rand(rngd, 1:5) : 0 for _ in a:b, _ in (b + 1):n]
            end
            q = randperm(rngd, n); r = randperm(rngd, n)
            B = A[q, r]
            dm = MP._fine_decomposition(B)
            @test dm.matched
            @test sort([length(rows) for (rows, _) in dm.blocks]) == sort(sizes)
            @test dm.removed == count(!iszero, A) - sum(abs2, sizes)
            expected = prod(permanent(BigInt, A[a:b, a:b]) for (a, b) in zip(starts, stops))
            @test permanent(BigInt, B) == expected
            @test permanent(BigInt, B; method = :ryser) == expected
            @test permanent(Float64.(B)) ≈ expected rtol = 1e-12
            n <= 8 && @test ref_perm(big.(B)) == expected
            p = MP.plan(B)
            @test p.method === :blocks && p.decomposition.block_sizes == [length(rows) for (rows, _) in dm.blocks]
            @test p.decomposition.removed == dm.removed
            # Removed entries are exactly those on no perfect matching (n ≤ 8).
            if n <= 8
                inblock = falses(n, n)
                for (rows, cols) in dm.blocks
                    inblock[rows, cols] .= true
                end
                P = Int.(.!iszero.(B))
                for i in 1:n, j in 1:n
                    iszero(B[i, j]) && continue
                    @test inblock[i, j] == on_matching(P, i, j)
                end
            end
        end
        # Random sparse patterns, n ≤ 8: zero detection, removal and value against brute force.
        for trial in 1:150
            n = rand(rngd, 2:8)
            B = [rand(rngd) < 0.35 ? rand(rngd, -4:4) : 0 for _ in 1:n, _ in 1:n]
            P = Int.(.!iszero.(B))
            haspm = ref_perm(big.(P)) > 0
            dm = MP._fine_decomposition(B)
            @test dm.matched == haspm
            @test (MP._perfect_matching(B) !== nothing) == haspm
            if haspm
                M = MP._perfect_matching(B)
                @test isperm(M) && all(i -> !iszero(B[i, M[i]]), 1:n)
                @test dm.removed == count(ij -> !iszero(B[ij]) && !on_matching(P, ij[1], ij[2]),
                                          CartesianIndices(B))
            else
                # The Hall witness: rows whose nonzeros lie in one column fewer.
                hr, hc = dm.hall_rows, dm.hall_cols
                @test length(hc) == length(hr) - 1
                @test all(iszero, B[hr, setdiff(1:n, hc)])
            end
            @test permanent(B) == ref_perm(big.(B))
            @test permanent(B // 3) == ref_perm(big.(B) .// 3)
            @test permanent(Float64.(B)) ≈ ref_perm(big.(B)) atol = 1e-9
        end
        # A directed acyclic graph: per(I + λA) = 1 for every λ, n blocks of size 1.
        n = 40
        Adag = [i < j && rand(rngd) < 0.3 ? rand(rngd, 1:9) : 0 for i in 1:n, j in 1:n]
        q = randperm(rngd, n)
        Adag = Adag[q, q]                                   # relabel the vertices
        Id = [i == j ? 1 : 0 for i in 1:n, j in 1:n]
        for λ in (1, 3, -7)
            @test permanent(Id + λ * Adag) === 1
            @test permanent(BigInt, Id + λ * Adag) == 1
            @test permanent((Id + λ * Adag) // 2) === 1 // 2^n
        end
        for λ in (0.5, 3.0, -2.0, 1e10, 1e300)
            @test permanent(Id + λ * Adag) === 1.0
            @test permanent(complex.(Id + λ * Adag)) === 1.0 + 0.0im
        end
        for k in 2:8                                        # small floats too
            @test permanent(Id[1:k, 1:k] + 3.7 * striu(k)) === 1.0
        end
        p = MP.plan(Id + 2.0 * Adag)
        @test p.method === :blocks && p.decomposition.block_sizes == ones(Int, n)
        @test p.decomposition.perfect_matching && p.decomposition.removed == count(!iszero, Adag)
        @test occursin("40 blocks of sizes 1 (×40)", sprint(show, MIME"text/plain"(), p))
        # A long path: deep enough to overflow a recursive search.
        n = 3000
        path = zeros(Bool, n, n)
        for i in 1:n
            path[i, i] = true
            i < n && (path[i, i + 1] = true)
        end
        @test permanent(path) === 1
        @test permanent(path') === 1
        # Hall's condition violated with no zero row or column: rows 1:4 meet only
        # columns 1:3. The permanent is zero without any kernel, and plan says why.
        H = rand(rngd, 1:5, 10, 10)
        H[1:4, 4:10] .= 0
        @test MP._perfect_matching(H) === nothing
        @test permanent(H) === 0
        @test permanent(Float64.(H)) === 0.0
        @test permanent(BigInt, H) == 0
        p = MP.plan(H)
        @test p.method === :none && p.decomposition.perfect_matching == false
        @test occursin("rows 1, 2, 3, 4 have their nonzeros in only 3 columns 1, 2, 3", p.note)
        @test occursin("no perfect matching", sprint(show, MIME"text/plain"(), p))
        @test occursin("row 2 is zero", MP.plan([1 1; 0 0]).note)
        # Large factors with a zero elsewhere: no overflow, and no kernel at 30 × 30.
        Z = ones(Int, 30, 30); Z[1:5, 5:30] .= 0
        @test permanent(Z) === 0
        # Semirings: only the pattern (`iszero`) is used.
        maxplus(A) = [iszero(a) ? zero(MaxPlus) : MaxPlus(Float64(a)) for a in A]
        Ab = zeros(Int, 8, 8)
        Ab[1:3, 1:3] = rand(rngd, 1:9, 3, 3); Ab[4:8, 4:8] = rand(rngd, 1:9, 5, 5)
        Ab[1:3, 4:8] = rand(rngd, 0:9, 3, 5)
        q = randperm(rngd, 8)
        Mp = maxplus(Ab[q, reverse(q)])
        @test permanent(Mp) == permanent(Mp; method = :naive)
        @test [length(r) for (r, _) in MP._fine_decomposition(Mp).blocks] |> sort == [3, 5]
        D = maxplus(Id[1:12, 1:12] + striu(12))
        @test permanent(D) == MaxPlus(12.0)
        @test MP.plan(D).method === :blocks
        # Explicit methods keep their behaviour (no decomposition).
        @test MP.plan(Id + 2 * Adag; method = :frontier).method === :frontier
        @test MP.plan(Id + 2 * Adag; method = :frontier).decomposition === nothing
    end
    @testset "tree decompositions (planning for :treewidth)" begin
        shuffle(A) = A[randperm(rng, size(A, 1)), randperm(rng, size(A, 2))]
        heuristics = (:min_degree, :min_fill)
        # Valid decompositions of random patterns: square, rectangular, with zero rows
        # and columns, and a single row.
        for (m, n, p) in ((8, 8, 0.3), (12, 12, 0.15), (6, 11, 0.4), (15, 15, 0.1), (1, 9, 0.5))
            for _ in 1:10, h in heuristics
                S = rand(rng, 1:3, m, n) .* (rand(rng, m, n) .< p)
                td = MP._tree_decomposition(S, h)
                @test MP._check_tree_decomposition(S, td)
                @test td.width == maximum(length, td.bags) - 1
                @test sum(length, td.edges) == count(!iszero, S)
            end
        end
        # Exact treewidths of the bipartite graph: a tree (diagonal plus a dense first
        # row) has 1, a cycle (two cyclic diagonals) 2, and K_{n,n} (a dense matrix) n.
        Tr = [i == j || i == 1 ? 1 : 0 for i in 1:150, j in 1:150]
        Cy = [mod(j - i, 100) <= 1 ? 1 : 0 for i in 1:100, j in 1:100]
        for h in heuristics
            @test MP._tree_decomposition(shuffle(Tr), h).width == 1
            @test MP._tree_decomposition(shuffle(Cy), h).width == 2
            @test MP._tree_decomposition(rand(rng, 1:3, 12, 12), h).width == 12
        end
        # Bounds of Cifuentes & Parrilo (2016), Example 2.5: a band of half-width w has
        # treewidth at most 2w + 1. A dense first row and column add at most 2. Neither
        # bound depends on the row and column order.
        for (n, w) in ((60, 2), (200, 3), (300, 5))
            B = banded(rng, n, w, r -> rand(r, 1:3))
            Ar = copy(B); Ar[1, :] .= 1; Ar[:, 1] .= 1
            for M in (B, shuffle(B)), h in heuristics
                td = MP._tree_decomposition(M, h)
                @test td.width <= 2w + 1
                @test MP._check_tree_decomposition(M, td)
            end
            for M in (Ar, shuffle(Ar))
                td = MP._tree_plan(M)
                @test td.width <= 2w + 3
                @test isfinite(td.cost)
                @test !isfinite(MP._frontier_plan(M).cost) || n <= 64
            end
        end
        # The plan is the cheaper of the two heuristics.
        A = shuffle(banded(rng, 120, 3, r -> rand(r, 1:3)))
        @test MP._tree_plan(A).cost == min(MP._tree_decomposition(A, :min_degree).cost,
                                           MP._tree_decomposition(A, :min_fill).cost)
        # On a dense matrix the estimate counts the joins of the star-shaped tree: it is of
        # the order of 2^n, like :frontier's.
        D20 = rand(rng, 1:3, 20, 20)
        @test 2.0^20 < MP._tree_plan(D20).cost < 2.0^20 * 40
        # More than 64 vertices in a bag: infeasible, reported with the 64-vertex limit.
        td = MP._tree_plan(rand(rng, 1:3, 70, 70))
        @test !isfinite(td.cost) && td.width == MP.TREE_MAX_BAG
        @test !MP._check_tree_decomposition(ones(Int, 70, 70), td)
        @test_throws ArgumentError MP._eliminate(ones(Int, 3, 3), :min_width)
    end
    @testset "tree-decomposition DP (:treewidth)" begin
        shuffle(A) = A[randperm(rng, size(A, 1)), randperm(rng, size(A, 2))]
        # Random patterns, square and rectangular, sparse to dense, against Ryser.
        for _ in 1:200
            m = rand(rng, 1:9); n = rand(rng, m:10)
            S = rand(rng, -3:3, m, n) .* (rand(rng, m, n) .< rand(rng, (0.2, 0.4, 0.7, 1.0)))
            @test permanent(BigInt, S; method = :treewidth) == permanent(BigInt, S; method = :ryser)
        end
        # Closed form for the arrowhead without band: a₁₁ = d₁, a₁ⱼ = rⱼ, aⱼ₁ = cⱼ,
        # aⱼⱼ = dⱼ, zeros elsewhere. A permutation either fixes 1 (all diagonal) or is the
        # transposition (1 j), so per = Π dᵢ + Σ_{j≥2} rⱼ cⱼ Π_{i≥2, i≠j} dᵢ. At n = 200 it
        # is out of reach of the dense methods and of :frontier (n open columns).
        n = 200
        d, r, c = rand(rng, 1:3, n), rand(rng, 1:3, n), rand(rng, 1:3, n)
        Aw = zeros(Int, n, n)
        for i in 1:n
            Aw[i, i] = d[i]
        end
        Aw[1, 2:n] = r[2:n]; Aw[2:n, 1] = c[2:n]
        D = prod(big.(d[2:n]))
        closed = d[1] * D + sum(r[j] * c[j] * (D ÷ d[j]) for j in 2:n)
        @test permanent(BigInt, Aw; method = :treewidth) == closed
        @test permanent(BigInt, shuffle(Aw); method = :treewidth) == closed
        @test !isfinite(MP._frontier_plan(Aw).cost)
        # Bands and bordered bands: equal to :frontier where both run, shuffled or not.
        for (n, w) in ((40, 2), (120, 3), (60, 4))
            B = banded(rng, n, w, r -> rand(r, -3:3))
            x = permanent(BigInt, B; method = :frontier)
            @test permanent(BigInt, B; method = :treewidth) == x
            @test permanent(BigInt, shuffle(B); method = :treewidth) == x
            Ar = copy(B); Ar[1, :] .= rand(rng, 1:3, n); Ar[:, 1] .= rand(rng, 1:3, n)
            n <= 64 && @test permanent(BigInt, Ar; method = :treewidth) ==
                             permanent(BigInt, Ar; method = :frontier)
        end
        # A shuffled tridiagonal all-ones matrix: per = F_{n+1}.
        T90 = [abs(i - j) <= 1 ? 1 : 0 for i in 1:90, j in 1:90]
        @test permanent(BigInt, shuffle(T90); method = :treewidth) == fibonacci(91)
        # Element types: wrapping machine integers, Gaussian integers, rationals, floats,
        # Bool, and the generic ring ℤ/8ℤ (no division anywhere in the DP).
        S = rand(rng, -3:3, 11, 11) .* (rand(rng, 11, 11) .< 0.35)
        ref = permanent(BigInt, S; method = :ryser)
        @test permanent(S; method = :treewidth) == ref
        @test permanent(Int128, S; method = :treewidth) == ref
        G = complex.(S, rand(rng, -2:2, 11, 11) .* (S .!= 0))
        @test permanent(G; method = :treewidth) == permanent(G; method = :ryser)
        @test permanent(S .// 5; method = :treewidth) == ref // 5^11
        @test permanent(Float64.(S); method = :treewidth) ≈ ref rtol = 1e-12
        F = randn(rng, ComplexF64, 14, 14) .* (rand(rng, 14, 14) .< 0.3)
        F[diagind(F)] .= randn(rng, ComplexF64, 14)    # a perfect matching: per(F) ≠ 0
        @test permanent(F; method = :treewidth) ≈ permanent(F; method = :glynn) rtol = 1e-10
        @test permanent(S .!= 0; method = :treewidth) == permanent(S .!= 0; method = :ryser)
        Zs = Z8.(rand(rng, 0:7, 8, 8) .* (rand(rng, 8, 8) .< 0.5))
        @test permanent(Zs; method = :treewidth) == permanent(Zs; method = :ryser)
        # Floating point: the DP adds only products of entries, so nonnegative inputs keep
        # full relative accuracy. The entries k/1024 are exact in Float64, so the exact
        # value is per(K)/1024^n for the integer matrix K.
        K = banded(rng, 150, 3, r -> rand(r, 0:1023)); K[1, :] .= rand(rng, 1:1023, 150)
        K[:, 1] .= rand(rng, 1:1023, 150)
        exact = permanent(BigInt, K; method = :treewidth) // big(1024)^150
        @test abs(permanent(K ./ 1024; method = :treewidth) / exact - 1) < 1e-12
        # Zero rows, zero columns, disconnected patterns, rectangular free columns.
        @test permanent([1 0 0; 0 0 0; 0 0 1]; method = :treewidth) == 0
        @test permanent([1 0 1; 1 0 1; 0 0 1]; method = :treewidth) == 0
        Dg = zeros(Int, 9, 9); Dg[1:4, 1:4] = rand(rng, 1:3, 4, 4); Dg[5:9, 5:9] = rand(rng, 1:3, 5, 5)
        @test permanent(BigInt, Dg; method = :treewidth) ==
              permanent(BigInt, Dg[1:4, 1:4]) * permanent(BigInt, Dg[5:9, 5:9])
        @test permanent([1 1 0 0 0; 0 0 1 1 0]; method = :treewidth) == 4
        # Overflow is detected as for the other exact methods.
        @test_throws OverflowError permanent(shuffle(Matrix{Int}(I, 25, 25) .+ (T90[1:25, 1:25] .* 10^4)); method = :treewidth)
        # Large passes run on tasks (tables of at least TREE_PARALLEL_STATES entries; a
        # band of half-width 7 has 3432): the result is bitwise the same for any number of
        # tasks, and exact in BigInt.
        Bp = shuffle(banded(rng, 120, 7, randn))
        tdp = MP._tree_plan(Bp)
        x1 = MP._treewidth_dp(Bp, tdp; ntasks = 1)
        @test MP._treewidth_dp(Bp, tdp; ntasks = 3) === x1
        @test MP._treewidth_dp(Bp, tdp; ntasks = 8) === x1
        @test MP._treewidth_dp(Bp, tdp, true) === x1
        @test permanent(Bp; method = :treewidth) === x1
        Bi = shuffle(banded(rng, 120, 7, r -> rand(r, -2:2)))
        @test MP._treewidth_dp(big.(Bi), MP._tree_plan(Bi); ntasks = 4) ==
              permanent(BigInt, Bi; method = :frontier)
        # The grouped join equals the plain sum over pairs of disjoint masks.
        Wj = MP.FrontierWork{Int}(4)
        for _ in 1:50
            ka = unique(rand(rng, UInt64(0):UInt64(0xff), rand(rng, 1:60)))
            kb = unique(rand(rng, UInt64(0):UInt64(0xff), rand(rng, 1:60)))
            va = rand(rng, -3:3, length(ka)); vb = rand(rng, -3:3, length(kb))
            jk, jv = MP._tree_join(ka, va, kb, vb, 1, Wj)
            ref = Dict{UInt64, Int}()
            for (s1, v1) in zip(ka, va), (s2, v2) in zip(kb, vb)
                iszero(s1 & s2) && (ref[s1 | s2] = get(ref, s1 | s2, 0) + v1 * v2)
            end
            @test Dict(zip(jk, jv)) == ref
        end
        # A join where both branches reach column 3: per = 2·11 + 2·7 + 3·11 = 69; letting
        # both branches use column 3 would give 90. Rows as given and transposed.
        Aj = [2 0 3; 0 11 7]
        tdj = MP._tree_plan(Aj)
        @test any(k -> count(==(k), tdj.parent) >= 2, eachindex(tdj.parent))   # has a join
        @test permanent(Aj; method = :treewidth) == 69
        @test permanent(permutedims(Aj); method = :treewidth) == 69
        @test permanent(big.(Aj) .// 1; method = :treewidth) == 69
        # State counts: subsets S of a bag with r rows and c columns such that
        # |S ∩ rows| − |S ∩ cols| = f − below_rows for f forgotten columns matched
        # (f = below_cols when square, 0 ≤ f ≤ below_cols otherwise), counted directly.
        @test MP._tree_states([5], 2, false, 1, 1) == 2         # {} and {column}
        for r in 0:3, c in 0:3, br in 0:3, bc in 0:4, square in (true, false)
            bag = vcat(1:r, 100 .+ (1:c))
            fs = square ? (bc:bc) : (0:bc)
            want = sum(binomial(r, p) * binomial(c, q) for p in 0:r, q in 0:c
                       if any(f -> p - q == f - br, fs); init = 0)
            @test MP._tree_states(bag, 99, square, br, bc) == want
        end
        # Refusals: no decomposition within 64-vertex bags; no accelerator path.
        @test_throws ArgumentError permanent(rand(rng, 1:3, 70, 70); method = :treewidth)
        err = try permanent(rand(rng, 1:3, 70, 70); method = :treewidth) catch e; e end
        @test occursin("64", err.msg)
    end
    @testset ":auto with :treewidth" begin
        shuffle(A) = A[randperm(rng, size(A, 1)), randperm(rng, size(A, 2))]
        arrowhead(n, w) = (A = banded(rng, n, w, r -> rand(r, 1:3)); A[1, :] .= rand(rng, 1:3, n);
                           A[:, 1] .= rand(rng, 1:3, n); A)
        # An arrowhead: :frontier cannot run it, the dense methods are out of reach, so
        # :auto plans a tree and hands the plan to the run (likewise a :frontier plan).
        Aw = shuffle(arrowhead(150, 2))
        @test !isfinite(MP._frontier_plan(Aw).cost)
        tp = MP._Decision()
        @test MP._select_exact(:auto, Aw, Inf, nothing, tp)[1] === :treewidth
        @test tp.plan isa MP.TreeDecomposition && MP._check_tree_decomposition(Aw, tp.plan)
        tp = MP._Decision()
        @test MP._select_field(:auto, Float64.(Aw), true, Float64, tp) === :treewidth
        @test tp.plan isa MP.TreeDecomposition
        x = permanent(BigInt, Aw; method = :treewidth)
        @test permanent(BigInt, Aw) == x
        @test permanent(Float64.(Aw)) ≈ x rtol = 1e-12
        @test permanent(big.(Aw) .// 1) == x
        # Plain bands stay with :frontier, which is cheaper there; dense matrices with the
        # dense methods (no tree is planned: more than half the entries are nonzero).
        B = shuffle(banded(rng, 200, 3, r -> rand(r, 1:3)))
        tp = MP._Decision()
        @test MP._select_exact(:auto, B, Inf, nothing, tp)[1] === :frontier
        @test tp.plan isa MP.FrontierPlan && tp.plan.cost == MP._frontier_plan(B).cost
        @test MP._treewidth_cost(ones(Int, 30, 30), Inf) === (Inf, nothing)
        @test MP._select_field(:auto, rand(rng, 20, 20), true, Float64) === :glynn
        # The planning charge is checked before planning.
        @test MP._treewidth_cost(Aw, 1.0) === (Inf, nothing)
        c, td = MP._treewidth_cost(Aw, Inf)
        @test isfinite(c) && td isa MP.TreeDecomposition
        @test c > MP.TREE_SETUP_COST * length(Aw)
        # The heap-based elimination agrees with a direct scan of all vertices on small
        # graphs: same (key, vertex) order, hence the same elimination order.
        function scan_order(A, h)
            adj = MP._bipartite_adjacency(A); N = length(adj); alive = trues(N); order = Int[]
            for _ in 1:N
                best = 0; bkey = (typemax(Int), typemax(Int))
                for v in 1:N
                    alive[v] || continue
                    d = length(adj[v]); d >= MP.TREE_MAX_BAG && continue
                    key = h === :min_fill ? (MP._fill_count(adj, v), d) : (d, 0)
                    key < bkey && ((best, bkey) = (v, key))
                end
                best == 0 && break
                nb = collect(adj[best]); push!(order, best)
                for u in nb
                    delete!(adj[u], best)
                    for w in nb
                        w == u || push!(adj[u], w)
                    end
                end
                empty!(adj[best]); alive[best] = false
            end
            return order
        end
        for _ in 1:60
            m = rand(rng, 1:25); n = rand(rng, m:30)
            A = rand(rng, m, n) .< rand(rng, (0.05, 0.15, 0.4, 0.8))
            for h in (:min_degree, :min_fill)
                @test MP._eliminate(A, h)[1] == scan_order(A, h)
            end
        end
    end
    @testset "limits" begin
        @test_throws ArgumentError permanent(randn(70, 70); method = :frontier)
        @test_throws ArgumentError permanent(randn(70, 70); method = :multiset)
        @test_throws ArgumentError permanent(randn(70, 70); method = :multiset_dp)
    end
end

@testset "accelerator backend (KernelAbstractions.CPU)" begin
    # The same KernelAbstractions kernel runs on Metal/CUDA/ROCm; the CPU backend checks
    # its logic everywhere. (benchmark/gpu/run_metal.jl exercises Metal on Apple GPUs.)
    # Before the extension is loaded, a backend gives an explanatory error.
    @test_throws ArgumentError MP._mod_sum_backend(:nobackend, zeros(UInt32, 1, 1, 1),
                                                   zeros(UInt32, 1, 1), MP.AlternatingWeights(),
                                                   MP._mod_lanes(1, false), 1)
    @eval using KernelAbstractions
    be = KernelAbstractions.CPU()
    rng = MersenneTwister(13)
    cases = (rand(rng, 0:1, 6, 6), rand(rng, -3:3, 9, 9), rand(rng, -3:3, 5, 8),
             Complex.(rand(rng, -2:2, 7, 7), rand(rng, -2:2, 7, 7)),
             rand(rng, -big(2)^80:big(2)^80, 6, 6), rand(rng, -3:3, 4, 4) .// rand(rng, 1:3, 4, 4),
             rand(rng, 0:1, 14, 14), Int8[3;;], rand(rng, -2:2, 3, 12))
    for A in cases, meth in (:auto, :glynn, :ryser)
        @test permanent(A; backend = be, method = meth) == permanent(A)
        @test typeof(permanent(A; backend = be, method = meth)) == typeof(permanent(A))
    end
    @test permanent(zeros(Int, 3, 3); backend = be) === 0
    @test permanent(zeros(Int, 0, 0); backend = be) === 1
    # Fine Dulmage–Mendelsohn blocks under :auto, as on the CPU: a block-triangular
    # matrix (blocks of 20 on the device and 5 on the CPU) under row and column
    # permutations, and a Hall violation with no zero row or column.
    Bt = zeros(Int, 25, 25); Bt[1:20, 1:20] = rand(rng, 1:3, 20, 20)
    Bt[21:25, 21:25] = rand(rng, 1:3, 5, 5); Bt[1:20, 21:25] = rand(rng, 0:3, 20, 5)
    q = randperm(rng, 25); r = randperm(rng, 25)
    @test permanent(Int128, Bt[q, r]; backend = be) ==
          permanent(Int128, Bt[1:20, 1:20]) * permanent(Int128, Bt[21:25, 21:25])
    Hb = rand(rng, 1:3, 18, 18); Hb[1:4, 4:18] .= 0
    @test permanent(Hb; backend = be) === 0
    @test permanent(Float64.(Bt[q, r]); backend = be) ≈ permanent(Float64.(Bt[q, r])) rtol = 1e-10
    @test_throws OverflowError permanent(ones(Int, 21, 21); backend = be)
    @test permanent(BigInt, ones(Int, 21, 21); backend = be) == factorial(big(21))
    # Floating point on a backend with Float64: real, complex, rectangular, Float32 input,
    # against BigFloat (small n) and the CPU path (larger n); every method allowed.
    for A in (randn(rng, 10, 10), randn(rng, 6, 9), randn(rng, ComplexF64, 9, 9),
              randn(rng, ComplexF64, 5, 8), rand(rng, Float32, 7, 7), [2.5;;], randn(rng, 1, 4))
        ref = permanent(big.(A))
        for meth in (:auto, :glynn, :ryser)
            r = permanent(A; backend = be, method = meth)
            @test typeof(r) == typeof(permanent(A))
            @test isapprox(r, ref; rtol = real(eltype(A)) === Float32 ? 1e-6 : 1e-12)
        end
    end
    Af = randn(rng, 18, 18)
    @test isapprox(permanent(Af; backend = be), permanent(Af); rtol = 1e-10)
    Af = randn(rng, ComplexF64, 14, 17)
    @test isapprox(permanent(Af; backend = be), permanent(Af); rtol = 1e-10)
    # The layout (waves, block length) changes only the rounding, not the series.
    Df, v0f, wf, nbf = MP._glynn_parts(randn(rng, 12, 12))
    for (wi, ml) in ((1, 0), (4, 2), (64, 5), (1 << 16, 12))
        @test MP._float_sum_backend(be, Df, v0f, wf, nbf; wave_items = wi, max_len_bits = ml) ≈
              MP._gray_sum(Df, v0f, wf, nbf, false)
    end
    # Same matrix, same result: the reduction order is fixed.
    @test permanent(Af; backend = be) === permanent(Af; backend = be)
    # Block decomposition with floats: small blocks on the CPU, the rest on the device.
    Bf = zeros(40, 40)
    Bf[1:18, 1:18] = randn(rng, 18, 18); Bf[19:22, 19:22] = randn(rng, 4, 4)
    Bf[23:40, 23:40] = randn(rng, 18, 18)
    @test isapprox(permanent(Bf; backend = be), permanent(Bf); rtol = 1e-10)
    # Float32 block products are accumulated in Float64 here too.
    for d in ([1f-30, 1f-30, 1f30, 1f30], [1f30, 1f30, 1f-30, 1f-30])
        A = Matrix(Diagonal(d))
        @test permanent(A; backend = be) === permanent(A)
        @test permanent(complex(A); backend = be) === permanent(complex(A))
    end
    # Float64 blocks on the device whose permanents are out of range.
    X, Y = 1 .+ rand(rng, 17, 17), 1 .+ rand(rng, 17, 17)
    Bf = cat(ldexp(1.0, 100) .* X, ldexp(1.0, -100) .* Y; dims = (1, 2))
    @test permanent(Bf; backend = be) ≈ permanent(X) * permanent(Y) rtol = 1e-10
    @test_throws ArgumentError permanent(randn(4, 4); backend = be, method = :multiset)
    @test_throws ArgumentError permanent(big.(randn(4, 4)); backend = be)
    # A backend without Float64 (as Metal) refuses floats but still takes exact input.
    @eval struct _NoFloat64Backend <: KernelAbstractions.Backend end
    @eval KernelAbstractions.supports_float64(::_NoFloat64Backend) = false
    @test_throws ArgumentError permanent(randn(4, 4); backend = _NoFloat64Backend())
    @test_throws ArgumentError permanent(rand(0:1, 4, 4); backend = be, method = :naive)
    @test_throws ArgumentError permanent(rand(0:1, 4, 4); backend = be, method = :frontier)
    # Multiset series on the device: random repeat patterns (columns or rows), integer,
    # Gaussian and rational, explicit and automatic.
    for trial in 1:40
        m = rand(rng, 1:7); n = rand(rng, m:9)
        base = rand(rng, -3:3, m, rand(rng, 1:n))
        A = base[:, rand(rng, 1:size(base, 2), n)]
        m == n && rand(rng, Bool) && (A = permutedims(A))
        trial % 3 == 0 && (A = Complex.(A, rand(rng, -1:1, m, n)))
        trial % 5 == 0 && eltype(A) <: Integer && (A = A .// 2)
        for meth in (:multiset, :auto)
            @test permanent(A; backend = be, method = meth) == permanent(A)
        end
    end
    @test permanent(BigInt, ones(Int, 50, 50); backend = be) == factorial(big(50))
    @test MP._backend_choice(ones(Int, 50, 50)) === :multiset
    @test MP._backend_choice(rand(rng, -3:3, 20, 20)) === :glynn
    Cm = rand(rng, -9:9, 20, 7)
    Am = Cm[:, [d for d in 1:7 for _ in 1:(d < 7 ? 3 : 2)]]
    Km = MP._mod_prime_count(MP._log2_magnitude_bound(Am), 1)
    Sm = MP._mod_multiset_setup(Am, Km)
    @test MP._mod_multiset_sum(Sm, false) == MP._mod_multiset_sum_backend(be, Sm)   # residue level
    for (wi, ml) in ((1, 0), (8, 2), (64, 5), (1 << 16, 12))
        r = MP._mod_multiset_sum_backend(be, Sm; wave_items = wi, max_len_bits = ml)
        @test MP._mod_finish(r, :multiset, 20, 20, Sm.L, Int) == permanent(BigInt, Am)
    end
    # Block decomposition with a backend: small components on the CPU, large ones on the
    # device; zero and overflow behaviour as on the CPU.
    Bd = zeros(Int, 40, 40)
    Bd[1:18, 1:18] = rand(rng, 0:1, 18, 18)
    Bd[19:36, 19:36] = rand(rng, -2:2, 18, 18)
    Bd[37:40, 37:40] = rand(rng, 1:3, 4, 4)
    q1 = randperm(rng, 40); q2 = randperm(rng, 40)
    @test permanent(BigInt, Bd[q1, q2]; backend = be) == permanent(BigInt, Bd)
    Zb = zeros(Int, 25, 25); Zb[1:24, 1:24] .= 1
    @test permanent(Zb; backend = be) === 0
    # Many waves and blocks (forced small): the result must not depend on the layout.
    for A in (rand(rng, -9:9, 12, 12), rand(rng, -4:4, 7, 11),
              Complex.(rand(rng, -3:3, 10, 10), rand(rng, -3:3, 10, 10)))
        for alg in (:glynn, :ryser)
            lB = MP._log2_magnitude_bound(A)
            K = MP._mod_prime_count(lB, 1)
            D, v0, w, L, nbits = MP._mod_setup(A, alg, K)
            ref = MP._mod_sum(D, v0, w, L, nbits, false)
            for (wi, ml) in ((1, 0), (4, 2), (64, 3), (1 << 16, 12))
                @test MP._mod_sum_backend(be, D, v0, w, L, nbits; wave_items = wi, max_len_bits = ml) == ref
            end
        end
    end
end

@testset "identities" begin
    @testset "per(J_n) = n!" begin
        for n in 1:20
            @test permanent(ones(Int, n, n)) == factorial(n)
        end
        for n in (21, 22, 25)
            @test permanent(BigInt, ones(Int, n, n)) == factorial(big(n))
            @test permanent(ones(BigInt, n, n)) == factorial(big(n))
            @test permanent(Int128, ones(Int, n, n)) == factorial(big(n))
        end
        @test permanent(BigInt, ones(Int, 25, 25); method = :ryser) == factorial(big(25))
        @test permanent(ones(25, 25)) ≈ Float64(factorial(big(25))) rtol = 1e-9   # J_n is ill-conditioned for Glynn/Ryser
    end
    @testset "per(J_n - I) = derangements" begin
        for n in 1:16
            @test permanent(ones(Int, n, n) - I) == derangements(n)
        end
    end
    @testset "Fourier matrices" begin
        for (n, val) in ((13, 175747), (17, 25219857), (21, 4548104883))
            p = permanent(fourier(n))
            @test abs(p - val) / val < 1e-12
            @test abs(imag(p)) / val < 1e-12
        end
    end
    @testset "circulant with three consecutive ones = Lucas(n) + 2" begin
        for n in 3:24
            C = [mod(j - i, n) <= 2 ? 1 : 0 for i in 1:n, j in 1:n]
            @test permanent(C) == lucas(n) + 2
        end
    end
    @testset "rectangular all-ones: per(J_{m×n}) = n!/(n-m)!" begin
        for n in 1:14, m in 1:n
            @test permanent(ones(Int, m, n)) == factorial(big(n)) ÷ factorial(big(n - m))
        end
    end
    @testset "rectangular identities (Küçük 2025)" begin
        # Küçük, Symmetry 17 (2025) 507, doi:10.3390/sym17040507: Theorem 1, per(A) is the
        # sum of the permanents of the m×m submatrices A[:, S], |S| = m; and §2 (after
        # Bebiano 1982), padding with n-m rows of ones gives per([A; J]) = (n-m)!·per(A).
        rng = Xoshiro(507)
        for n in 2:10, m in 1:n-1, trial in 1:2
            A = rand(rng, -4:4, m, n)
            p = permanent(BigInt, A)
            subsets = [findall(k -> isodd(s >> (k - 1)), 1:n) for s in 0:(2^n - 1) if count_ones(s) == m]
            @test p == sum(permanent(BigInt, A[:, S]) for S in subsets)
            @test permanent(BigInt, [A; ones(Int, n - m, n)]) == factorial(big(n - m)) * p
            Z = complex.(A, rand(rng, -4:4, m, n))
            @test permanent(Z) == sum(permanent(Z[:, S]) for S in subsets)
        end
        # Floating point, complex.
        F = randn(rng, ComplexF64, 6, 12)
        Fs = [findall(k -> isodd(s >> (k - 1)), 1:12) for s in 0:(2^12 - 1) if count_ones(s) == 6]
        @test permanent(F) ≈ sum(permanent(F[:, S]) for S in Fs) rtol = 1e-10
        @test permanent([F; ones(6, 12)]) ≈ factorial(6) * permanent(F) rtol = 1e-10
    end
end

@testset "inequalities for positive semidefinite matrices" begin
    # For Hermitian PSD A, B (Gram matrices G G'), in every order:
    #   Schur (1918):   det A ≤ per A;
    #   Marcus (1963):  per A ≥ Π A_ii;
    #   Chollet:        per(A ∘ B) ≤ per A · per B (Chollet 1982; proved in every order
    #                   by Z. Liu, Zenodo 10.5281/zenodo.24423034, and T. Zhang,
    #                   arXiv:2612.07595, both preprints);
    #   Schur–Oppenheim: det A · det B ≤ per(A ∘ B), the determinant companion of
    #                   Chollet's inequality. Classical: A ∘ B is PSD (Schur product
    #                   theorem), so per(A ∘ B) ≥ det(A ∘ B) by Schur (1918), and
    #                   det(A ∘ B) ≥ det A · det B by Oppenheim's inequality (1930) with
    #                   Hadamard's. It is the case H = {1} of the general two-matrix
    #                   determinant lower bound of Y. Lavi, "The generalized quadratic
    #                   inequality for permanents through order five", 2026, Prop. 1.2
    #                   (preprint, Zenodo 10.5281/zenodo.25072092).
    # The alternating series must keep these positive results accurate.
    rng = Xoshiro(2612)
    gram(G) = G * G'
    # Exact: integer Gram matrices (also of lower rank, where det A = 0).
    for n in 1:9, trial in 1:3
        A = gram(big.(rand(rng, -3:3, n, rand(rng, max(1, n - 2):n + 1))))
        B = gram(big.(rand(rng, -3:3, n, n)))
        pA, pB, pAB = permanent(A), permanent(B), permanent(A .* B)
        dA, dB = det(Rational{BigInt}.(A)), det(Rational{BigInt}.(B))
        @test dA <= pA
        @test prod(A[i, i] for i in 1:n) <= pA
        @test pAB <= pA * pB
        @test dA * dB <= pAB
    end
    # Floating point, real and complex, up to n = 20; a relative slack covers rounding.
    le(x, y) = x <= y + 1e-9 * abs(y)
    for T in (Float64, ComplexF64), n in (2, 5, 9, 14, 20)
        A = gram(randn(rng, T, n, n) ./ sqrt(n))
        B = gram(randn(rng, T, n, n) ./ sqrt(n))
        pA, pB, pAB = permanent(A), permanent(B), permanent(A .* B)
        for p in (pA, pB, pAB)
            @test abs(imag(p)) <= 1e-9 * abs(p)
        end
        @test le(real(det(A)), real(pA))
        @test le(prod(real(A[i, i]) for i in 1:n), real(pA))
        @test le(real(pAB), real(pA) * real(pB))
        @test le(real(det(A) * det(B)), real(pAB))
    end
end

@testset "invariances" begin
    rng = MersenneTwister(11)
    for (m, n) in ((7, 7), (5, 9), (12, 12))
        A = rand(rng, -5:5, m, n)
        p = permanent(BigInt, A)
        @test permanent(BigInt, A[randperm(rng, m), :]) == p
        @test permanent(BigInt, A[:, randperm(rng, n)]) == p
        @test permanent(BigInt, permutedims(A)) == p
        @test permanent(BigInt, transpose(A)) == p
        @test permanent(BigInt, view(A, :, :)) == p
        # multilinearity in row 1
        B = copy(A); B[1, :] .*= 3
        @test permanent(BigInt, B) == 3p
        x = rand(rng, -5:5, n); y = rand(rng, -5:5, n)
        X = copy(A); X[1, :] = x
        Y = copy(A); Y[1, :] = y
        S = copy(A); S[1, :] = x + y
        @test permanent(BigInt, S) == permanent(BigInt, X) + permanent(BigInt, Y)
    end
    F = randn(rng, ComplexF64, 10, 10)
    @test permanent(F) ≈ permanent(transpose(F)) rtol = 1e-12
end

@testset "rationals, generic rings, floats" begin
    @test permanent([1//2 1//3; 1//5 1//7]) == 29//210
    @test permanent(Rational{BigInt}[1//3 1//7 1//11; 1//13 1//17 1//19; 1//23 1//29 1//31]) ==
          ref_perm(Rational{BigInt}[1//3 1//7 1//11; 1//13 1//17 1//19; 1//23 1//29 1//31])
    rng = MersenneTwister(5)
    Q = rand(rng, -3:3, 13, 13) .// rand(rng, 1:4, 13, 13)
    QB = Rational{BigInt}.(Q)
    @test permanent(QB) == permanent(QB; method = :ryser) == permanent(QB; method = :glynn)
    @test permanent(QB) == permanent(numerator.(QB .* lcm(denominator.(QB)))) // lcm(denominator.(QB))^13
    # ℤ/8ℤ: 2 is not invertible; Ryser and naive remain exact, Glynn is refused.
    A = rand(rng, 0:7, 6, 6)
    Z = Z8.(A)
    expected = Z8(mod(permanent(BigInt, A), 8))
    @test permanent(Z; method = :ryser) == expected
    @test permanent(Z; method = :naive) == expected
    @test permanent(Z; method = :multiset) == expected
    @test permanent(Z; method = :frontier) == expected
    @test permanent(Z) == expected
    @test_throws ArgumentError permanent(Z; method = :glynn)
    # GF(7), opted in to exact halving: Glynn and Nijenhuis–Wilf (whose finish must not
    # need Int × GF7) on square matrices. A rectangular Glynn would divide by (n-m)!,
    # zero in GF(7) for n - m ≥ 7, so rectangular matrices use Ryser and an explicit
    # Glynn is refused.
    A = rand(rng, 0:6, 12, 12)
    expected = GF7(permanent(BigInt, A))
    for m in (:auto, :glynn, :ryser, :naive, :frontier)
        @test permanent(GF7.(A); method = m) == expected
    end
    A = rand(rng, 0:6, 10, 20)
    expected = GF7(permanent(BigInt, A))
    @test permanent(GF7.(A)) == expected
    @test permanent(GF7.(A); method = :ryser) == expected
    @test MatrixPermanents.plan(GF7.(A)).method !== :glynn
    err = try permanent(GF7.(A); method = :glynn) catch e; e end
    @test err isa ArgumentError && occursin("(n-m)!", err.msg)
    Rf = rand(rng, 5, 9)                                  # floats keep rectangular Glynn
    @test permanent(Rf; method = :glynn) ≈ permanent(Rf; method = :ryser) rtol = 1e-12
    @test MatrixPermanents.plan(rand(rng, 20, 30)).method === :glynn
    # Max-plus: the subtraction-free methods give the best assignment.
    C = rand(rng, 1:20, 7, 7)
    best = maximum(sum(C[i, p[i]] for i in 1:7) for p in Iterators.filter(allunique,
                   Iterators.product(ntuple(_ -> 1:7, 7)...)))
    for m in (:naive, :frontier, :treewidth, :multiset_dp, :auto)
        @test permanent(MaxPlus.(C); method = m) == MaxPlus(best)
    end
    # :auto avoids the subtracting methods; asked for by name, they refuse.
    @test !MatrixPermanents._subtractive(MaxPlus)
    @test MatrixPermanents._subtractive(GF7) && MatrixPermanents._subtractive(Float64)
    for m in (:ryser, :glynn, :multiset, :dft)
        err = try permanent(MaxPlus.(C); method = m) catch e; e end
        @test err isa ArgumentError && occursin("defines no `-`", err.msg)
    end
    Cbig = rand(rng, 1:20, 22, 22)                        # dense: naive is all that remains
    @test MatrixPermanents.plan(MaxPlus.(Cbig)).method === :naive
    @test all(p -> first(p) in (:naive, :frontier, :treewidth, :multiset_dp) || last(p) == Inf,
              MatrixPermanents.plan(MaxPlus.(Cbig)).compared)
    Rp = rand(rng, 1:9, 16, 4)[:, repeat(1:4, inner = 4)]   # repeated columns
    @test MatrixPermanents.plan(MaxPlus.(Rp)).method === :multiset_dp
    @test permanent(MaxPlus.(Rp)) == permanent(MaxPlus.(Rp); method = :frontier)
    Bd = [abs(i - j) <= 2 ? MaxPlus(Float64(mod(3i + 5j, 11))) : zero(MaxPlus) for i in 1:60, j in 1:60]
    @test MatrixPermanents.plan(Bd).method === :frontier
    @test permanent(Bd) == permanent(Bd; method = :treewidth)
    # Against brute force, with repeated columns and zeros (-Inf). The multiset DP counts
    # free columns as sums of one(T): convert(MaxPlus, 3) would add 3 to the score.
    for _ in 1:80
        n = rand(rng, 1:7); k = rand(rng, 1:n)
        X = rand(rng, 1:9, n, k)[:, rand(rng, 1:k, n)]
        rand(rng, Bool) && (X = permutedims(X))
        X[rand(rng, 1:n), rand(rng, 1:n)] = 0
        M = [x == 0 ? zero(MaxPlus) : MaxPlus(x) for x in X]
        ps = [p for p in Iterators.product(ntuple(_ -> 1:n, n)...)
              if allunique(p) && all(X[i, p[i]] != 0 for i in 1:n)]
        ref = isempty(ps) ? -Inf : maximum(sum(X[i, p[i]] for i in 1:n) for p in ps)
        for m in (:multiset_dp, :frontier, :treewidth, :naive, :auto)
            @test permanent(M; method = m) == MaxPlus(ref)
        end
    end
    # Complex rationals take the generic exact path.
    CQ = Complex.(rand(rng, -3:3, 5, 5) .// 2, rand(rng, -3:3, 5, 5) .// 3)
    @test permanent(CQ) == ref_perm(Complex{Rational{BigInt}}.(CQ))
    # BigFloat
    Bf = big.(randn(rng, 7, 7))
    @test permanent(Bf; method = :glynn) ≈ ref_perm(Bf) rtol = 1e-60
    # Float32 accumulates in Float64.
    F32 = randn(rng, Float32, 12, 12)
    @test permanent(F32) == Float32(permanent(Float64.(F32)))
    # Rectangular floating point, all methods.
    R = randn(rng, 6, 14)
    r = ref_perm(big.(R))
    for meth in METHODS
        @test permanent(R; method = meth) ≈ r rtol = 1e-9
    end
end

@testset "overflow behaviour" begin
    @test_throws OverflowError permanent(ones(Int, 21, 21))       # 21! > typemax(Int)
    @test_throws OverflowError permanent(fill(typemax(Int) ÷ 4, 2, 2))          # 2a² wraps
    @test permanent(BigInt, fill(typemax(Int) ÷ 4, 2, 2)) == 2 * big(typemax(Int) ÷ 4)^2
    @test permanent(Int128, ones(Int, 21, 21)) == factorial(big(21))
    @test_throws OverflowError permanent(fill(1 // 2^40, 2, 2))                 # 2/2^80
    @test permanent(fill(big(1) // 2^40, 2, 2)) == big(2) // big(2)^80
end

@testset "thread-count invariance" begin
    rng = MersenneTwister(3)
    # The last: block triangular (fine Dulmage–Mendelsohn blocks of 18 and 17).
    Dm = randn(MersenneTwister(4), 35, 35); Dm[19:35, 1:18] .= 0
    for A in (rand(rng, 0:1, 20, 20), randn(rng, 20, 20), randn(rng, ComplexF64, 19, 19),
              rand(rng, -3:3, 12, 18), big.(rand(rng, -9:9, 15, 15)), Dm)
        @test permanent(A; threads = true) == permanent(A; threads = false)
        if eltype(A) <: AbstractFloat
            @test permanent(A; threads = true) === permanent(A; threads = false)   # bitwise
        end
    end
    # Bitwise identity across separately started processes with 1 and 3 threads.
    script = """
        using MatrixPermanents, Random, LinearAlgebra
        A = randn(MersenneTwister(1), ComplexF64, 18, 18)
        B = rand(MersenneTwister(2), 30, 30) .* (rand(MersenneTwister(3), 30, 30) .< 0.3) + I
        W = [i == j ? 1.0 + 0im : 0.02im for i in 1:30, j in 1:30]
        print(repr(reinterpret(UInt64, [permanent(A)])), repr(permanent_bounds(B)),
              repr(bethe_permanent(B).beliefs), repr(permanent_minors(A[1:12, 1:12])),
              repr(permanent_estimate(W; method = :walk, nsamples = 50_000, seed = 1)),
              repr(permanent_estimate(B; method = :sis, nsamples = 2000, seed = 1).logvalue),
              repr(permanent_estimate(B; method = :sis, proposal = :bp, nsamples = 500,
                                      seed = 1, marginals = true)),
              repr(loop_hafnian(A[1:16, 1:16] + transpose(A[1:16, 1:16]))))
    """
    project = dirname(Base.active_project())
    out(t) = read(`$(Base.julia_cmd()) --startup-file=no -t $t --project=$project -e $script`, String)
    @test out(1) == out(3)
end

@testset "magnitude bound" begin
    rng = MersenneTwister(2)
    for _ in 1:200
        n = rand(rng, 1:7); m = rand(rng, 1:n)
        A = rand(rng, -6:6, m, n)
        B = MP._magnitude_bound(A)
        @test abs(ref_perm(big.(A))) <= B
        Ac = Complex.(A, rand(rng, -6:6, m, n))
        @test abs(ref_perm(Complex{BigInt}.(Ac))) <= MP._magnitude_bound(Ac)
    end
    @test MP._magnitude_bound(ones(Int, 20, 20)) / factorial(20) < 1 + 1e-5   # CLL is tight on J
end

@testset "rarely used paths" begin
    rng = MersenneTwister(11)
    # :naive on more than 64 columns tracks used columns in a BitVector.
    for (m, n) in ((2, 70), (3, 80))
        A = rand(rng, -5:5, m, n)
        @test permanent(BigInt, A; method = :naive) == ref_perm(big.(A))
    end
    # A bound beyond the prime table (2^126900) falls back to in-place GMP arithmetic;
    # n = 14 gives several Gray-code blocks, each initialised from its first code.
    # per(c·A) = cⁿ·per(A) is an exact reference.
    A = rand(rng, -9:9, 14, 14)
    c = big(2)^10000 + 1
    ref = c^14 * permanent(BigInt, A)
    for meth in (:glynn, :ryser), th in (false, true)
        @test permanent(c .* big.(A); method = meth, threads = th) == ref
    end
end

@testset "small dense float matrices (single-allocation Glynn)" begin
    rng = Xoshiro(8)
    for n in 1:(MP.SMALL_GLYNN_MAX_N + 1), T in (Float64, ComplexF64)
        A = randn(rng, T, n, n)
        ref = permanent(big.(A))
        p = permanent(A)
        @test p isa T
        @test abs(p - ref) <= 1e-12 * max(1, abs(ref))
        @test permanent(A; method = :glynn) ≈ permanent(A; method = :ryser) rtol = 1e-12
        @test permanent(view(A, :, :)) === p                # copying path, same kernel
        @test permanent(A; threads = false) === p
    end
    @test permanent([1.0 2; 3 4]) == 10.0
    @test permanent(Float32[1 2; 3 4]) === 10.0f0
    @test permanent(zeros(5, 5)) == 0.0
    B = [1.0 2 0 0; 3 4 0 0; 0 0 5 6; 0 0 7 8]               # two blocks
    @test permanent(B) == 10.0 * 82.0
    A = randn(rng, ComplexF64, 6, 6)
    f(A) = permanent(A)
    f(A)
    @test (@allocated f(A)) <= 256                      # the row-sum vector only
end

@testset "power-of-two equilibration (columns of different scales)" begin
    rng = Xoshiro(21)
    exactp(A) = permanent(Complex{Rational{BigInt}}.(A))
    relerr(x, A) = (e = exactp(A); Float64(abs(Complex{BigFloat}(x) - e) / abs(e)))
    # Glynn and Ryser sum over column subsets; columns of very different scales made
    # them lose every digit (relative errors up to 1e68) before equilibration.
    A = rand(rng, 20, 20) .* repeat([1.0, 1e-3, 1e-6, 1e-9]', 20, 5)
    for m in (:auto, :glynn, :ryser)
        @test relerr(permanent(A; method = m), A) < 1e-10
    end
    A = randn(rng, ComplexF64, 14, 14) .* [exp2(-30rand(rng)) for _ in 1:1, _ in 1:14]
    @test relerr(permanent(A), A) < 1e-10
    F = rand(rng, 30) .* 1e-6                         # two column classes, multiset series
    A = hcat(repeat(F, 1, 15), repeat(1 .- F, 1, 15))
    @test relerr(permanent(A; method = :multiset), A) < 1e-6
    # Even 2×2: Glynn computes ((a+b)(c+d) - (a-b)(c-d))/2, which was 0 here.
    @test permanent([1.0 1e-20; 1.0 1e-20]) ≈ 2e-20 rtol = 1e-14
    A = rand(rng, 8, 8) .* [exp2(-40rand(rng)) for _ in 1:1, _ in 1:8]    # small kernel
    @test relerr(permanent(A), A) < 1e-12
    @test permanent(view(A, :, :)) === permanent(A)                      # both small paths
    # The identity per(A) = 2^e per(B), exactly.
    A = randn(rng, 9, 9) .* [exp2(-8j) for _ in 1:9, j in 1:9]
    B, e = MP._equilibrate(A)
    @test B !== A && exactp(A) == exactp(B) * (big(2) // 1)^e
    @test all(j -> 1 <= sum(abs, B[:, j]) < 2, 1:9)                # column sums in [1, 2)
    # A single sweep putting the largest entries in [1, 2) was not enough: with one column
    # far larger than the rest, the row factors followed that column and the others
    # lost up to 6 digits (Glynn, n = 8) or 13 (permanent_minors). Balancing removes any
    # diagonal scaling, of rows, of columns or of both, on every path.
    for n in (8, 10), k in 1:4
        G = randn(rng, n, n)
        for A in (G .* exp2.(rand(rng, -40:40, 1, n)), exp2.(rand(rng, -40:40, n, 1)) .* G,
                  exp2.(rand(rng, -40:40, n, 1)) .* G .* exp2.(rand(rng, -40:40, 1, n)),
                  abs.(G) .* exp2.(rand(rng, -40:40, 1, n)))
            @test relerr(permanent(A), A) < 1e-11
            @test relerr(permanent(A; method = :glynn), A) < 1e-11
        end
    end
    # Typical matrices are left as they are (bitwise unchanged results); so are
    # matrices with a zero line or a non-finite entry.
    A = rand(rng, 30, 30)
    @test MP._equilibrate(A)[1] === A
    Z = copy(A); Z[3, :] .= 0
    @test MP._equilibrate(Z)[1] === Z && permanent(Z) == 0
    N = [1.0 NaN 0.0; 1e-30 1.0 2.0; 1.0 1.0 1.0] .* [1 1e-20 1]
    @test MP._equilibrate(N)[1] === N && isnan(permanent(N))
    # BigFloat goes through the same path.
    A = big.(rand(rng, 10, 10)) .* [big(2.0)^(-50j) for _ in 1:1, j in 1:10]
    @test Float64(abs(permanent(A) - exactp(A)) / exactp(A)) < 1e-60
    # The accelerator path (KernelAbstractions CPU backend) equilibrates too.
    A = rand(rng, 16, 16) .* repeat([1.0, 1e-8]', 16, 8)
    @test relerr(permanent(A; backend = KernelAbstractions.CPU()), A) < 1e-10
end

@testset "split-word tier: rows with bounds near 2^62" begin
    # The split-word kernel narrows the Glynn differences ±2a_ij to Int64, so it must
    # refuse rows with 2 r_i ≥ 2^63 (regression: these threw InexactError).
    a = 3 * big(2)^61                                  # r < 2^63, but 2a > 2^63
    A = BigInt.(ones(Int, 12, 12)); A[1, 1] = a
    ref = factorial(big(12)) + (a - 1) * factorial(big(11))
    @test MP._lane_layout(A) === nothing
    for meth in (:auto, :glynn, :ryser), th in (false, true)
        @test permanent(A; method = meth, threads = th) == ref
    end
    @test permanent(Rational{BigInt}.(A)) == ref
    @test permanent(-A) == ref                         # n even: per(-A) = per(A)
    R = BigInt.(ones(Int, 8, 11)); R[1, :] .= big(2)^59  # row bound 11·2^59 > 2^62
    @test MP._lane_layout(R) === nothing
    @test permanent(R) == permanent(R; method = :naive)
    B = BigInt.(ones(Int, 12, 12)); B[1, 1] = big(2)^61  # row bound just below 2^62
    @test MP._lane_layout(B) !== nothing
    @test permanent(B) == factorial(big(12)) + (big(2)^61 - 1) * factorial(big(11))
    rng = Xoshiro(62)
    for _ in 1:20
        n = rand(rng, 6:8)
        C = BigInt.(rand(rng, -1:1, n, n))
        C[rand(rng, 1:n), :] .= rand(rng, -big(2)^62:big(2)^62, n) .÷ n
        @test permanent(C) == permanent(C; method = :naive)
    end
end

@testset "MatrixPermanents.plan" begin
    rng = MersenneTwister(2026)
    arrow(n) = (A = zeros(Int, n, n); for i in 1:n; A[i, i] = 2; A[1, i] = 1; A[i, 1] = 1; end; A)
    band = banded(rng, 200, 1, _ -> 1)
    blocks = zeros(Int, 30, 30); blocks[1:15, 1:15] .= 1; blocks[16:30, 16:30] .= 2
    cases = [big.(band) => :frontier, big.(arrow(300)) => :treewidth, Float64.(arrow(300)) => :treewidth,
             big.(ones(Int, 21, 21)) => :multiset, big.(rand(rng, -9:9, 18, 18)) => :glynn,
             rand(rng, 20, 20) => :glynn, rand(rng, 5, 5) => :glynn, [1 2; 3 4; 5 6] => :naive,
             big.(rand(rng, -9:9, 12, 12)) .// 7 => :glynn, big.(blocks) => :blocks,
             zeros(Int, 0, 3) => :none, [1 2 3; 0 0 0] => :none]
    blocks = big.(blocks)
    for (A, alg) in cases
        p = MP.plan(A)
        @test p.method === alg
        @test p.size == size(A) && p.element_type === eltype(A)
        @test p.result_type === typeof(permanent(A))
        @test p.transposed == (size(A, 1) > size(A, 2))
        # The planned method computes the same value as :auto (blocks and trivial cases
        # have no single method).
        if alg !== :blocks && alg !== :none
            @test permanent(A; method = alg) == permanent(A) || permanent(A; method = alg) ≈ permanent(A)
            @test isfinite(p.cost) && p.cost > 0
        end
        @test occursin("PermanentPlan for a $(size(A, 1))×$(size(A, 2)) matrix", sprint(show, MIME"text/plain"(), p))
    end
    p = MP.plan(blocks)
    @test length(p.blocks) == 2 && all(b -> b.method === :multiset, p.blocks)
    @test p.cost ≈ sum(b.cost for b in p.blocks)
    # :auto records every candidate it compared, and the chosen one is the cheapest.
    p = MP.plan(big.(arrow(300)))
    @test first.(p.compared) == [:naive, :multiset, :frontier, :treewidth]
    @test p.cost == minimum(last.(p.compared))
    # Arithmetic follows the magnitude bound; the result type follows the input.
    @test MP.plan(rand(rng, -9:9, 10, 10)).arithmetic == "Int64 (wrapping)"
    @test MP.plan(BigInt, ones(Int, 40, 40); method = :glynn).arithmetic == "multi-modular (8 primes)"
    @test MP.plan(BigInt, ones(Int, 40, 40); method = :glynn).result_type === BigInt
    @test MP.plan(Float32.(rand(rng, 12, 12))).arithmetic == "Float64"
    # Explicit methods: their own cost (a dense 40×40 Glynn is hours), no comparison.
    p = MP.plan(ones(Int, 40, 40); method = :glynn)
    @test p.method === :glynn && isempty(p.compared) && p.cost * MP._UNIT_SECONDS > 3600
    # Structure: the frontier width, checked against a direct count over the plan's order.
    s = MP.plan(BigInt, band).structure
    @test (s.nnz, s.distinct_columns, s.frontier_width, s.treewidth) == (598, 200, 3, 2)
    A = [rand(rng) < 0.08 ? rand(rng, 1:3) : 0 for _ in 1:40, _ in 1:40]
    fp = MP._frontier_plan(A)
    if isfinite(fp.cost)
        B = fp.transpose ? permutedims(A) : A
        opened = falses(size(B, 2)); w = 0
        for (t, i) in enumerate(fp.order)
            done = [j for j in axes(B, 2) if !any(!iszero, B[fp.order[(t + 1):end], j])]
            opened .|= .!iszero.(B[i, :])
            w = max(w, count(opened))
            opened[done] .= false
        end
        @test MP.plan(A).structure.frontier_width == w
    end
    # The same refusals as permanent, with the same messages.
    msg(f) = try f(); "" catch e; sprint(showerror, e) end
    for (A, m) in ((ones(2, 2), :laplace), (rand(rng, 3, 3), :dft), (ones(2, 64), :ryser),
                   (rand(rng, 70, 70), :frontier), (rand(rng, 70, 70), :treewidth))
        e = msg(() -> permanent(A; method = m))
        @test !isempty(e) && msg(() -> MP.plan(A; method = m)) == e
    end
end

@testset "logpermanent" begin
    rng = Xoshiro(2026)
    # log 200! (per(J₂₀₀) overflows Float64), and other all-ones matrices.
    l, sg = logpermanent(ones(200, 200))
    @test isapprox(l, sum(log, 1:200); rtol = 1e-12) && sg === 1.0
    @test permanent(ones(200, 200)) == Inf
    l, sg = logpermanent(ones(Int, 30, 30))                  # Int would overflow
    @test l ≈ log(factorial(big(30))) rtol = 1e-14
    @test_throws OverflowError permanent(ones(Int, 30, 30))
    l, z = logpermanent(fill((1 + 1im) * 1e200, 4, 4))      # 24·(1+i)⁴·10⁸⁰⁰ = -96·10⁸⁰⁰
    @test l ≈ log(96) + 800 * log(10) rtol = 1e-14
    @test z ≈ -1 && z isa ComplexF64
    @test logpermanent(fill(1e300, 5, 5))[1] ≈ 5 * log(1e300) + log(120) rtol = 1e-14
    @test logpermanent(fill(1e-300, 6, 6))[1] ≈ 6 * log(1e-300) + log(720) rtol = 1e-14
    # Agreement with log|permanent| where that is finite, sign and phase included.
    for n in 1:14, T in (Float64, ComplexF64, Float32)
        A = randn(rng, T, n, n)
        p = permanent(A)
        l, sg = logpermanent(A)
        @test l isa Float64 && sg isa (T <: Complex ? ComplexF64 : Float64)
        tol = T === Float32 ? 1e-6 : 1e-11                  # permanent rounds to Float32
        @test l ≈ log(abs(p)) atol = tol * max(1, abs(log(abs(p))))
        @test sg ≈ p / abs(p) rtol = T === Float32 ? 1e-5 : 1e-10
        @test logpermanent(A; method = :ryser)[1] ≈ l atol = 1e-9
    end
    for A in (rand(rng, -9:9, 9, 9), rand(rng, -9:9, 5, 8), big.(rand(rng, -9:9, 7, 7)),
              rand(rng, -9:9, 6, 6) .// rand(rng, 1:9, 6, 6), Complex.(rand(rng, -3:3, 6, 6), rand(rng, -3:3, 6, 6)),
              Complex{Rational{Int}}.(rand(rng, -3:3, 5, 5) .// 2, rand(rng, -3:3, 5, 5) .// 3))
        p = permanent(A)
        l, sg = logpermanent(A)
        @test l isa Float64
        if iszero(p)
            @test (l, sg) == (-Inf, 0)
        else
            @test l ≈ Float64(log(abs(big(p)))) rtol = 1e-14
            @test sg ≈ (p isa Complex ? ComplexF64(p) / abs(ComplexF64(p)) : sign(p))
        end
    end
    @test logpermanent([1 2; 3 4]) === (log(10.0), 1.0)
    @test logpermanent([1 -2; 3 4]) === (log(2.0), -1.0)
    @test logpermanent([1 1; 1 -1]) === (-Inf, 0.0)
    @test logpermanent([1 1im; 1im 1]) === (-Inf, 0.0 + 0.0im)
    @test logpermanent(zeros(0, 0)) === (0.0, 1.0)
    @test logpermanent(zeros(Int, 0, 3)) === (0.0, 1.0)
    @test logpermanent(Int8[1 2; 3 4]) === (log(10.0), 1.0)
    @test logpermanent(Float64, [1 2; 3 4]) === logpermanent([1.0 2; 3 4])
    lb = logpermanent(big.([1.0 2; 3 4]))
    @test lb[1] isa BigFloat && lb[1] ≈ log(big(10))
    # Big exact values: exact first, then the logarithm.
    E = big.(rand(rng, 2^40:2^41, 12, 12))
    @test logpermanent(E)[1] ≈ Float64(log(permanent(E))) rtol = 1e-15
    # Blocks: the logarithm of a product is the sum of the blocks' logarithms.
    B1 = randn(rng, 10, 10); B2 = randn(rng, 12, 12); B3 = fill(1e200, 6, 6)
    D = zeros(28, 28); D[1:10, 1:10] = B1; D[11:22, 11:22] = B2; D[23:28, 23:28] = B3
    D[1:10, 11:28] = randn(rng, 10, 18)                     # block triangular
    q = randperm(rng, 28); r = randperm(rng, 28)
    parts = [logpermanent(B) for B in (B1, B2, B3)]
    l, sg = logpermanent(D[q, r])
    @test l ≈ sum(first, parts) rtol = 1e-12
    @test isfinite(l) && !isfinite(permanent(D))             # 1e200^6 · 6! overflows
    # The sign of a permuted block-triangular matrix: per is invariant under row and
    # column permutations (no sign change, unlike the determinant).
    @test sg == prod(last, parts)
    # No perfect matching, and a component with more rows than columns.
    H = randn(rng, 10, 10); H[1:4, 4:10] .= 0
    @test logpermanent(H) === (-Inf, 0.0)
    R = zeros(6, 9); R[1:3, 1:2] = randn(rng, 3, 2); R[4:6, 3:9] = randn(rng, 3, 7)
    @test logpermanent(R) === (-Inf, 0.0)
    # Underflow of the range-scaled value: recomputed in BigFloat. Only the naive
    # expansion sees the whole matrix (the decomposition and the equilibration of the
    # other paths would split it or rescale its columns).
    t = 1e-200
    U = [(j == 1 ? 1.0 : 0.0) + (i == j ? t : 0.0) for i in 1:8, j in 1:8]
    l, sg = logpermanent(U; method = :naive)
    @test l ≈ log1p(t) + 7 * log(t) rtol = 1e-14
    @test sg === 1.0
    @test logpermanent(U)[1] ≈ l rtol = 1e-14
    @test permanent(U; method = :naive) == 0.0               # underflows in Float64
    # Threads change nothing.
    for A in (randn(rng, 20, 20), randn(rng, ComplexF64, 18, 18), D[q, r])
        @test logpermanent(A; threads = true) === logpermanent(A; threads = false)
    end
    # Element types without a logarithm.
    # Badly scaled non-negative matrices against exact arithmetic. Without balancing the
    # errors reached 1.6e-6 at λ = 1e6 and 4.0 at λ = 1e9.
    for λ in (1e3, 1e6, 1e9, 1e12), seed in 1:25
        rng = Xoshiro(seed)
        A = λ .* (rand(rng, 8, 8) .< 0.4)
        foreach(i -> A[i, i] = 1, 1:8)
        t = logpermanent(Rational{BigInt}.(A))[1]
        @test logpermanent(A)[1] ≈ t atol = 1e-12
        @test logpermanent(A; method = :ryser)[1] ≈ t atol = 1e-12
        for method in (:auto, :glynn, :ryser)
            @test log(permanent(A; method)) ≈ t atol = 1e-12
        end
        W = exp10.(20 .* (2 .* rand(rng, 6, 6) .- 1))
        @test logpermanent(W)[1] ≈ logpermanent(Rational{BigInt}.(W))[1] atol = 1e-12
        @test permanent(W) ≈ Float64(permanent(Rational{BigInt}.(W))) rtol = 1e-12
    end
    W32 = Float32[1 1f6 0; 0 1 1f6; 1f6 0 1]                  # 1 + 1e18
    @test logpermanent(W32)[1] ≈ 18log(10) rtol = 1e-6
    # One tiny entry in a dense matrix does no harm: left alone, with the same digits.
    let A = rand(Xoshiro(3), 8, 8) .+ 0.1
        A[2, 3] = 1e-9
        @test MatrixPermanents._balance(A) === (A, 0)
    end
    # Exact scaling; well-scaled, signed and rectangular matrices are left alone.
    let A = [1.0 1e9 0; 0 1 1e9; 1 1 1], (B, k) = MatrixPermanents._balance(A)
        @test permanent(BigFloat.(B)) * big(2.0)^k == permanent(BigFloat.(A))
        for X in (rand(Xoshiro(1), 5, 5) .+ 0.5, -A, A[1:2, :], zeros(3, 3), [1e9 1; 0 0])
            @test MatrixPermanents._balance(X) === (X, 0)
        end
    end
    @test_throws ArgumentError logpermanent(Z8.([1 2; 3 4]))
    @test_throws ArgumentError logpermanent([1 2; 3 4]; method = :laplace)
end

@testset "permanent_minors" begin
    rng = Xoshiro(1890)
    dropij(A, i, j) = A[setdiff(axes(A, 1), i), setdiff(axes(A, 2), j)]
    ref_minors(A) = [permanent(dropij(A, i, j)) for i in axes(A, 1), j in axes(A, 2)]
    sparsify!(A) = (A[rand(rng, eachindex(A), length(A) ÷ 3)] .= 0; A)
    # Every entry is the permanent of its submatrix, up to n = 10, dense and sparse;
    # brute force for the smallest.
    @test all(permanent_minors(A) == [ref_perm(dropij(A, i, j)) for i in 1:5, j in 1:5]
              for A in (rand(rng, -3:3, 5, 5), rand(rng, 0:1, 5, 5)))
    for n in 2:10, sparse in (false, true)
        Ai = rand(rng, -3:3, n, n)
        Aq = rand(rng, -3:3, n, n) .// rand(rng, 1:5, n, n)
        Af = randn(rng, n, n)
        Ac = randn(rng, ComplexF64, n, n)
        Ag = Complex.(rand(rng, -2:2, n, n), rand(rng, -2:2, n, n))
        sparse && foreach(sparsify!, (Ai, Aq, Af, Ac, Ag))
        for A in (Ai, Aq, Ag, big.(Ai))
            D = permanent_minors(A)
            @test D == ref_minors(A)
            @test eltype(D) === typeof(permanent(A))
            # Laplace expansion along every row and column, exactly.
            @test all(sum(A[i, :] .* D[i, :]) == permanent(A) for i in 1:n)
            @test all(sum(A[:, j] .* D[:, j]) == permanent(A) for j in 1:n)
        end
        for A in (Af, Ac)
            D = permanent_minors(A)
            R = ref_minors(A)
            @test isapprox(D, R; rtol = 1e-11, atol = 1e-11 * maximum(abs, R))
            @test eltype(D) === eltype(A)
        end
    end
    # Fine Dulmage–Mendelsohn blocks, permuted: minors across blocks come from the
    # blocks' minors and permanents (zero above the block diagonal).
    for _ in 1:40
        n = rand(rng, 3:9)
        A = rand(rng, -2:2, n, n) .* (rand(rng, n, n) .< 0.3)
        A[diagind(A)] .= rand(rng, 1:3, n)
        @test permanent_minors(A) == ref_minors(A)
        @test isapprox(permanent_minors(Float64.(A)), ref_minors(A); atol = 1e-9)
    end
    T = zeros(Int, 9, 9)                   # blocks of 3, 4 and 2, block upper triangular
    T[1:3, 1:3] = rand(rng, 1:4, 3, 3); T[4:7, 4:7] = rand(rng, 1:4, 4, 4); T[8:9, 8:9] = rand(rng, 1:4, 2, 2)
    T[1:3, 4:9] = rand(rng, 0:2, 3, 6); T[4:7, 8:9] = rand(rng, 0:2, 4, 2)
    p, q = randperm(rng, 9), randperm(rng, 9)
    @test length(MP._fine_decomposition(T[p, q]).blocks) == 3
    @test permanent_minors(T[p, q]) == ref_minors(T[p, q])
    # A bidiagonal chain of 400 blocks of size 1: D[n, 1] is the product of the
    # superdiagonal, and the matrix is triangular, so D[i, i] = 1 and D[i, j] = 0 for i < j.
    n = 400
    B = Matrix(1.0I, n, n); B[diagind(B, 1)] .= 0.5
    D = permanent_minors(B)
    @test D[n, 1] == 0.5^(n - 1)
    @test all(D[i, i] == 1 for i in 1:n) && all(D[i, j] == 0 for j in 1:n for i in 1:(j - 1))
    # Largest matching misses one row: only minors removing a missable row and column.
    for _ in 1:30
        n = rand(rng, 3:7)
        A = rand(rng, -2:2, n, n) .* (rand(rng, n, n) .< 0.5)
        A[rand(rng, 1:n), :] .= 0
        @test permanent_minors(A) == ref_minors(A)
    end
    @test permanent_minors([1 0 0; 0 0 0; 0 0 1]) == [0 0 0; 0 1 0; 0 0 0]
    @test permanent_minors(zeros(Int, 4, 4)) == zeros(Int, 4, 4)      # misses four rows
    H = [1 1 0 0; 1 1 0 0; 1 1 0 0; 0 0 1 1]                           # misses one
    @test permanent_minors(H) == ref_minors(H)
    # Arithmetic tiers: Int64, Int128 words, word primes (real and Gaussian), BigInt.
    for (lo, T) in ((2^4, Int), (2^15, Int128), (2^40, BigInt))
        A = rand(rng, -lo:lo, 7, 7)
        @test permanent_minors(T, A) == ref_minors(T.(A))
    end
    @test MP._required_width(exp2(MP._log2_minor_bound(rand(rng, -2^15:2^15, 7, 7))), 0) == 128
    G = Complex.(rand(rng, -2^40:2^40, 6, 6), rand(rng, -2^40:2^40, 6, 6))
    @test permanent_minors(Complex{BigInt}, G) == ref_minors(Complex{BigInt}.(G))
    Q = rand(rng, -9:9, 6, 6) .// rand(rng, 1:9, 6, 6)
    @test permanent_minors(Rational{BigInt}, Q) == ref_minors(Rational{BigInt}.(Q))
    # Overflow is refused, naming the entry.
    @test_throws OverflowError permanent_minors(fill(2^20, 6, 6))
    @test permanent_minors(BigInt, fill(2^20, 6, 6)) == fill(big(2)^100 * 120, 6, 6)
    # Small and other element types.
    @test permanent_minors(zeros(Int, 0, 0)) == zeros(Int, 0, 0)
    @test permanent_minors(fill(5, 1, 1)) == fill(1, 1, 1)
    @test permanent_minors(Int8[1 2; 3 4]) == [4 3; 2 1] && eltype(permanent_minors(Int8[1 2; 3 4])) === Int
    @test permanent_minors(rand(Bool, 5, 5)) isa Matrix{Int}
    A = rand(rng, 0:7, 6, 6)
    @test permanent_minors(Z8.(A)) == Z8.(ref_minors(A))
    Ab = big.(randn(rng, 6, 6))
    @test isapprox(permanent_minors(Ab), ref_minors(Ab); rtol = 1e-60)
    A32 = randn(rng, Float32, 6, 6)
    @test isapprox(permanent_minors(A32), Float32.(ref_minors(Float64.(A32))); rtol = 1e-4)
    # A maximum matching misses row 5, so D[5, 5] is the only nonzero minor: a product of
    # blocks, accumulated in Float64 for Float32 and rounded once.
    for d in ([1f-30, 1f-30, 1f30, 1f30, 0f0], [1f30, 1f30, 1f-30, 1f-30, 0f0]), S in (Float32, ComplexF32)
        D = permanent_minors(Matrix{S}(Diagonal(d)))
        @test D isa Matrix{S}
        @test D[5, 5] ≈ 1 rtol = 8eps(Float32)
        @test count(!iszero, D) == 1
        d[5] = 1                           # the same product, in the assembly of blocks
        @test permanent_minors(Matrix{S}(Diagonal(d)))[5, 5] ≈ 1 rtol = 8eps(Float32)
        d[5] = 0
    end
    # Float64: products across blocks are redone in BigFloat when one leaves the range.
    for d in ([1e-200, 1e-200, 1e200, 1e200, 1.0], [1e200, 1e200, 1e-200, 1e-200, 1.0]), S in (Float64, ComplexF64)
        M = Matrix{S}(Diagonal(d)); M[1, 5] = 2
        D = permanent_minors(M)
        @test D isa Matrix{S}
        @test D ≈ convert(Matrix{S}, permanent_minors(big.(M))) rtol = 1e-13
        @test D[5, 5] ≈ 1 rtol = 1e-13
    end
    @test all(isnan, diag(permanent_minors(Matrix(Diagonal([NaN, 1.0, 1.0]))))[2:3])
    Cq = Complex.(rand(rng, -3:3, 4, 4) .// 2, rand(rng, -3:3, 4, 4) .// 3)
    @test permanent_minors(Cq) == ref_minors(Cq)
    # Columns on scales 2^±40 apart: equilibration keeps full accuracy.
    for _ in 1:20
        S = randn(rng, 8, 8) .* exp2.(rand(rng, -40:40, 1, 8))
        @test isapprox(permanent_minors(S), ref_minors(S); rtol = 1e-10)
    end
    @test permanent_minors(view(Float64.(H), :, :)) == ref_minors(Float64.(H))
    # Threads change nothing (bitwise).
    for A in (randn(rng, 18, 18), rand(rng, -3:3, 16, 16), randn(rng, ComplexF64, 15, 15))
        @test permanent_minors(A; threads = true) == permanent_minors(A; threads = false)
    end
    @test_throws ArgumentError permanent_minors(ones(3, 4))
    @test_throws ArgumentError permanent_minors(["a" "b"; "c" "d"])
    @test_throws ArgumentError permanent_minors(ones(63, 63))
end

@testset "Sinkhorn scaling, bounds and the Bethe permanent" begin
    rng = Xoshiro(1967)
    ds_residual(B) = max(maximum(abs.(sum(B; dims = 1) .- 1)), maximum(abs.(sum(B; dims = 2) .- 1)))
    function testmatrix(kind, n)
        kind == 1 && return rand(rng, n, n)                                       # dense
        kind == 2 && return rand(rng, n, n) .* (rand(rng, n, n) .< 0.35)          # sparse
        kind == 3 && return [abs(i - j) <= 2 ? rand(rng) : 0.0 for i in 1:n, j in 1:n]   # banded
        if kind == 4                                                              # block structured
            A = zeros(n, n); k = n ÷ 2
            A[1:k, 1:k] = rand(rng, k, k); A[(k + 1):n, (k + 1):n] = rand(rng, n - k, n - k)
            A[1:k, (k + 1):n] = rand(rng, k, n - k) .* (rand(rng, k, n - k) .< 0.3)
            p, q = randperm(rng, n), randperm(rng, n)
            return A[p, q]
        end
        if kind == 5                                                              # I + λA, reciprocal
            G = rand(rng, n, n) .< 0.25
            G = G .| G'
            return Matrix(1.0I, n, n) + rand(rng, 0.2:0.1:2.0) * (G .& .!Matrix(I, n, n))
        end
        return Float64.(rand(rng, 0:1, n, n))                                     # 0/1
    end
    for t in 1:240
        n = t <= 12 ? 20 : rand(rng, 1:14)
        A = testmatrix(t % 6 + 1, n)
        p = permanent(A)
        lp = p > 0 ? log(p) : -Inf
        lo, hi = permanent_bounds(A)
        b = bethe_permanent(A)
        if lp == -Inf
            @test (lo, hi) == (-Inf, -Inf)
            @test b.loglower == b.logupper == -Inf
            continue
        end
        slack = 1e-9 * (1 + abs(lp))
        @test lo - slack <= lp <= hi + slack
        @test b.loglower - slack <= lp <= b.logupper + slack
        @test lo >= b.loglower - slack && hi <= b.logupper + slack
        # Gurvits: Bethe ≤ per; Anari–Rezaei: per ≤ 2^(n/2) Bethe, at convergence.
        @test b.logbethe <= lp + slack
        b.converged && @test lp <= b.logbethe + b.gap + n / 2 * log(2) + slack
        # Beliefs are doubly stochastic to rounding (the lower bound requires it).
        isfinite(b.loglower) && @test ds_residual(b.beliefs) <= 1e-10
        @test all(b.beliefs[iszero.(A)] .== 0)
        # Sinkhorn: the identity log per(A) = log per(S) - Σ logr - Σ logc.
        r = MP.sinkhorn(A)
        @test r.converged && ds_residual(r.S) <= 1e-11
        @test log(permanent(r.S)) - sum(r.logr) - sum(r.logc) ≈ lp atol = 1e-10 * (1 + abs(lp))
    end
    # Tightness: a disjoint union of g-cycles has per = 2^(2n/g) Bethe, Bethe = 1, and
    # the upper bound is attained (Anari & Rezaei for g = 4, Dong & Jain for g = 6, 8).
    for k in (2, 3, 4)                           # cycles of length g = 2k
        Ck = [j == i || j == mod1(i + 1, k) ? 1.0 : 0.0 for i in 1:k, j in 1:k]
        A = kron(Matrix(1.0I, 3, 3), Ck)
        p, q = randperm(rng, 3k), randperm(rng, 3k)
        b = bethe_permanent(A[p, q])
        @test b.girths == fill(2k, 3)
        @test abs(b.logbethe) < 1e-9
        @test b.logupper ≈ 3 * log(2) atol = 1e-8          # = log per
        @test b.loglower <= 3 * log(2) <= b.logupper + 1e-12
    end
    # Uniform matrices: β = J/n, F(J/n) is the exact Bethe value, and the bounds hold.
    b = bethe_permanent(ones(6, 6))
    @test b.beliefs ≈ fill(1 / 6, 6, 6) && b.converged
    @test b.gap < 1e-9 && b.girths == [4]
    @test b.logbethe ≈ 36 * (1 / 6 * log(6) + 5 / 6 * log(5 / 6))
    # Convergence means a fixed point, not only row and column sums of 1, which every
    # block [p 1-p; 1-p p] has: v0.2.2 stopped at beliefs wrong by 0.023 on the first of
    # these with e = 1e-6, and called them converged. Reference: the same iteration in
    # 256-bit arithmetic, whose beliefs are the identity to 1e-40.
    for e in (1e-3, 1e-6, 1e-9, 1e-200)
        A = [1 0.7 e; 0.7 1 e; e e 1]
        b = bethe_permanent(A)
        @test b.converged && maximum(abs.(b.beliefs - I)) < 1e-8
        @test abs(b.logbethe) < 1e-8 && b.gap < 1e-8          # log Bethe = 0
        @test b.logbethe <= log(permanent(A)) <= b.logupper < Inf
    end
    # A maximum in the interior, from the same 256-bit iteration.
    A = [1.0 0.97 0.052 0.067; 0.97 1.0 0.07 0.041; 0.014 0.087 1.0 0.95; 0.098 0.061 0.37 1.0]
    b = bethe_permanent(A)
    @test b.converged && b.gap < 1e-9
    @test b.beliefs ≈ [0.8769130049648883 0.11876857876198911 0.0021544343098443275 0.0021639819632782806
                       0.11909989821038576 0.8766658496424935 0.0029083981687626787 0.001325853978358114
                       0.0003726752069162719 0.002319634348337308 0.9897018127667064 0.00760587767804004
                       0.003614421617809688 0.0022459372471801335 0.005235354754686614 0.9889042863803236] atol = 1e-7   # v0.2.2: 5e-5
    @test b.logbethe ≈ 0.0012290962374494302 atol = 1e-12
    # Too few sweeps for a slow drift to the boundary: said so, and the bracket holds.
    A = [1 1-1e-7 1e-9; 1-1e-7 1 1e-9; 1e-9 1e-9 1]
    b = bethe_permanent(A; maxiter = 50)
    @test !b.converged && b.loglower <= log(permanent(A)) <= b.logupper
    # Slow cases are accelerated. The sweeps alone (v0.2.3) did not converge on the last of
    # these in 10,000, and needed 4,361 on the second.
    slow(n, w, t) = [abs(i - j) <= w ? exp(t * sin(7.0 * i * j + i)) : 0.0 for i in 1:n, j in 1:n]
    for (n, t) in ((12, 8), (60, 5), (60, 8))
        A = slow(n, 4, t)
        b = bethe_permanent(A)
        @test b.converged && 300 < b.iterations < 1_000 && b.gap < 1e-6
        @test ds_residual(b.beliefs) <= 1e-10
        @test b.loglower <= logpermanent(A)[1] <= b.logupper
        @test Matrix(bethe_permanent(sparse(A)).beliefs) == b.beliefs
        plain = bethe_permanent(A; maxiter = 300)          # not yet accelerated
        @test !plain.converged && plain.iterations == 300
        for m in (301, 310, 330)                           # stops anywhere, with a valid bracket
            b = bethe_permanent(A; maxiter = m)
            @test b.iterations <= m && b.loglower <= logpermanent(A)[1] <= b.logupper
        end
    end
    # At a wrong permutation a sweep changes no belief, and the sums are 1. The certificate
    # refuses it. The maximum is the identity, with logs of the messages of the same size.
    let s = MP._nonnegative_support([1 0.7; 0.7 1], "test"), on = trues(2)
        for (x, right) in ((30.0, true), (-30.0, false))
            m = [s.row[e] == s.col[e] ? x : -x for e in eachindex(s.la)]
            β = MP._beliefs!(zeros(4), s, s.la, m, m, on)
            _, res, gap, ok = MP._bethe_confirmed(β, copy(m), copy(m), s, s.la, zeros(2), zeros(2),
                                                  on, on, 1e-10, 100)
            @test res <= 1e-10 && ok == right && (gap < 1e-9) == right
        end
    end
    # The small least-squares solver of the acceleration.
    X = randn(Xoshiro(1), 9, 5)
    G, y = X' * X, X[1, :]
    z = copy(y)
    @test MP._solve_scaled!(z, copy(G), 5)
    @test G * z ≈ y rtol = 1e-6
    @test !MP._solve_scaled!([1.0, 1.0], [1.0 0; 2 1], 2)          # not positive semidefinite
    # Exact cases: one perfect matching, or none; empty and 1×1.
    T = [1 2 0 0; 0 3 4 0; 0 0 5 6; 0 0 0 7]
    @test permanent_bounds(T) == (log(105), log(105)) || all(permanent_bounds(T) .≈ log(105))
    b = bethe_permanent(T)
    @test b.loglower ≈ log(105) && b.logupper ≈ log(105) && b.beliefs == Matrix(1.0I, 4, 4)
    @test permanent_bounds([1 1 0; 1 1 0; 1 1 0]) == (-Inf, -Inf)
    @test permanent_bounds(zeros(0, 0)) == (0.0, 0.0)
    @test permanent_bounds(fill(3, 1, 1))[1] ≈ log(3)
    @test bethe_permanent(zeros(0, 0)).logbethe == 0.0
    # Entries outside Float64's range, and exact element types.
    lo, hi = permanent_bounds(fill(big(10)^400, 3, 3))
    @test lo <= log(6) + 1200 * log(10) <= hi
    Q = rand(rng, 1:9, 7, 7) .// rand(rng, 1:9, 7, 7)
    lo, hi = permanent_bounds(Q)
    @test lo <= Float64(log(big(permanent(Q)))) <= hi
    @test permanent_bounds(rand(rng, 0:3, 6, 6) .> 0) isa Tuple{Float64, Float64}
    # Narang–Perkins 2 × 2 corrections of the Bethe lower bound: exact for disjoint
    # weighted 4-cycles (where Bethe loses up to a factor 2 per block), close to exact on
    # gadget chains (all-ones 2 × 2 blocks joined in a cycle by weak connectors), and
    # never above the permanent on 4-cycle-rich matrices with noise.
    D = zeros(8, 8)
    for k in 0:3
        D[2k+1:2k+2, 2k+1:2k+2] = rand(rng, 2, 2) .+ 0.1
    end
    p, q = randperm(rng, 8), randperm(rng, 8)
    @test permanent_bounds(D[p, q])[1] ≈ log(permanent(D)) rtol = 1e-9
    @test bethe_permanent(D[p, q]).loglower < log(permanent(D)) - 0.5
    chain = zeros(16, 16)
    for k in 0:7
        chain[2k+1:2k+2, 2k+1:2k+2] .= 1
        chain[2k+2, mod(2k + 2, 16) + 1] = 1e-3
    end
    lp = log(permanent(chain))
    @test lp - 1e-4 <= permanent_bounds(chain)[1] <= lp
    @test bethe_permanent(chain).loglower < lp - 5
    for t in 1:150
        m = rand(rng, 2:6); n = 2m
        A = zeros(n, n)
        for k in 0:m-1
            A[2k+1:2k+2, 2k+1:2k+2] = rand(rng, 2, 2) .+ 0.05
        end
        A .+= rand(rng, (0.0, 1e-3, 0.05, 0.3)) .* rand(rng, n, n) .* (rand(rng, n, n) .< 0.3)
        A = A[randperm(rng, n), randperm(rng, n)]
        lp = log(permanent(A))
        lo = permanent_bounds(A)[1]
        @test bethe_permanent(A).loglower - 1e-12 <= lo <= lp + 1e-9 * (1 + abs(lp))
    end
    # Bregman's bound is exact for a disjoint union of all-ones blocks.
    J = kron(Matrix(1.0I, 2, 2), ones(3, 3))
    @test permanent_bounds(J; bethe = false)[2] ≈ 2 * log(6)
    # Errors.
    @test_throws ArgumentError permanent_bounds([1 -1; 1 1])
    @test_throws ArgumentError bethe_permanent([1 1im; 1 1])
    @test_throws ArgumentError permanent_bounds(ones(2, 3))
    @test_throws ArgumentError permanent_bounds([1.0 NaN; 1 1])
    @test_throws ArgumentError bethe_permanent(ones(2, 2); damping = 1)
    @test_throws ArgumentError MP.sinkhorn([1 1; 0 0])
    @test_throws ArgumentError permanent_bounds(["a" "b"; "c" "d"])
end

@testset "errors" begin
    @test_throws ArgumentError permanent([1 2; 3 4]; method = :laplace)
    @test_throws ArgumentError permanent(["a" "b"; "c" "d"])
    @test_throws ArgumentError permanent(ones(2, 64); method = :ryser)
    @test_throws ArgumentError permanent(ones(Int, 2, 64); method = :glynn)
    @test permanent(ones(Int, 1, 80)) == 80                     # naive handles very wide m = 1
end

@testset "allocations in the hot loop" begin
    for A in (randn(16, 16), randn(ComplexF64, 16, 16), Int64.(rand(0:1, 16, 16)), Int128.(rand(0:1, 16, 16)))
        D, v0, w, nb = MP._glynn_parts(A)
        MP._gray_block_sum(D, v0, w, 0, 1 << nb)
        @test (@allocated MP._gray_block_sum(D, v0, w, 0, 1 << nb)) <= 512   # O(1): the row-sum copy only
    end
    A = rand(0:1, 20, 20)
    D, v0, w, nb = MP._glynn_parts(Int128.(A))
    Ds, v0s = MP._split_parts(D, v0, MP._lane_layout(A))
    MP._gray_block_sum(Ds, v0s, w, 0, 1 << nb)
    @test (@allocated MP._gray_block_sum(Ds, v0s, w, 0, 1 << nb)) <= 512
    Am = rand(-big(2)^90:big(2)^90, 14, 14)
    D, v0, w, nb = MP._glynn_parts(Am)
    K = MP._mod_prime_count(MP._log2_magnitude_bound(Am))
    L = MP._mod_lanes(K, false)
    Dm = Array{UInt32, 3}(undef, K, 14, nb); v0m = Matrix{UInt32}(undef, K, 14)
    for k in 1:K, i in 1:14
        v0m[k, i] = MP._to_mont(MP._residue(v0[i], L, k), L.p[k])
        for j in 1:nb
            Dm[k, i, j] = MP._to_mont(MP._residue(D[i, j], L, k), L.p[k])
        end
    end
    MP._mod_block_sum(Dm, v0m, w, L, 0, 1 << nb)
    @test (@allocated MP._mod_block_sum(Dm, v0m, w, L, 0, 1 << nb)) <= 16 * 1024   # fixed temporaries
    Bg = rand(big(2)^70:big(2)^71, 14, 14)
    D, v0, w, nb = MP._glynn_parts(Bg)
    MP._gray_block_sum(D, v0, w, 0, 1 << nb)
    @test (@allocated MP._gray_block_sum(D, v0, w, 0, 1 << nb)) <= 16 * 1024   # fixed temporaries, not per step
    Sm = MP._mod_multiset_setup(big.(rand(-2^60:2^60, 16, 8))[:, repeat(1:8, inner = 2)], 16)
    up, down = MP._mod_binomial_ratios(Sm)
    MP._mod_multiset_block_sum(Sm, up, down, 0, 8)                      # 3^8 terms
    @test (@allocated MP._mod_multiset_block_sum(Sm, up, down, 0, 8)) <= 16 * 1024
    # permanent_minors kernels: no allocation at all (scratch vectors are passed in).
    for (A, ring) in ((rand(0:1, 12, 12), MP._PlainRing()), (Int128.(rand(-3:3, 12, 12)), MP._PlainRing()),
                      (Int64.(rand(0:9, 12, 12)), MP._ModRing(2147483629)))
        acc = zero(A); v = zeros(eltype(A), 12); P = similar(v)
        @test allocs(MP._ryser_minors_block!, acc, A, ring, 0, 1 << 12, v, P) == 0
    end
    for A in (randn(12, 12), randn(ComplexF64, 12, 12))
        acc = zero(A); v = zeros(eltype(A), 12); P = similar(v)
        @test allocs(MP._glynn_minors_block!, acc, A, 0, 1 << 11, v, P) == 0
    end
    # The walk estimator: two work vectors per block of samples, nothing per step.
    for A in ([i == j ? 1.0 : 0.05 for i in 1:16, j in 1:16], [i == j ? 1.0im : 0.05 + 0im for i in 1:16, j in 1:16])
        μ, π, B = MP._best_dominance(A)
        W = MP._walk_tables(B, π)
        MP._walk_block(W, UInt64(1), 1, 1000)
        @test (@allocated MP._walk_block(W, UInt64(1), 1, 1000)) <= 512
        # The same with compressed-row tables (sparse input).
        Bs = MP._sparse_estimate_input(sparse(A))
        μ, π, Bd = MP._best_dominance(Bs)
        Ws = MP._walk_tables(Bd, π)
        MP._walk_block(Ws, UInt64(1), 1, 1000)
        @test (@allocated MP._walk_block(Ws, UInt64(1), 1, 1000)) <= 512
    end
    # A SIS trajectory without filtering (3 × 3 of ones: every scaled entry ≥ 1/3)
    # allocates nothing.
    g = MP._sis_graph(ones(3, 3))
    W = MP._SISWork(g)
    st = MP._xoshiro_stream(UInt64(1), 1)
    @test allocs(MP._sis_trajectory!, W, g, st) == 0
    # The same with belief-propagation proposals (repair queue and exact tail warm).
    g = MP._sis_graph([abs(i - j) <= 1 ? 1.0 + (i + j) / 10 : 0.0 for i in 1:20, j in 1:20]; bp = true)
    W = MP._SISWork(g)
    for _ in 1:3
        MP._sis_trajectory!(W, g, st)
    end
    @test allocs(MP._sis_trajectory!, W, g, st) == 0
    # Dense 40 × 40 blocks filter by Dulmage–Mendelsohn on most steps; the filter reuses
    # its buffers, with either proposal (issue #5: about 1.2 MB per trajectory before).
    D = Matrix{Float64}(I + (X = rand(Xoshiro(1), 40, 40); X[diagind(X)] .= 0; X))
    for bp in (false, true)
        g = MP._sis_graph(D; bp)
        W = MP._SISWork(g)
        for _ in 1:50
            MP._sis_trajectory!(W, g, st)
        end
        @test allocs(MP._sis_trajectory!, W, g, st) == 0
    end
end

@testset "sparse input" begin
    MP = MatrixPermanents
    @test Base.get_extension(MatrixPermanents, :MatrixPermanentsSparseArraysExt) !== nothing
    # Identical results for dense and sparse input: bounds, Bethe, Sinkhorn, dominance,
    # SIS (both proposals, with marginals), and :auto. The families are random sparse
    # patterns, some permuted, some without a perfect matching, some with a stored zero
    # or signed entries.
    same(a, b) = isequal(a, b)
    function same_estimate(r1, r2)
        for f in fieldnames(typeof(r1))
            f in (:blocks, :marginals) && continue
            same(getfield(r1, f), getfield(r2, f)) || return false
        end
        (r1.marginals === nothing) == (r2.marginals === nothing) || return false
        r1.marginals === nothing && return true
        return r2.marginals isa SparseMatrixCSC && Matrix(r2.marginals) == r1.marginals
    end
    rng = Xoshiro(20261215)
    for t in 1:120
        n = rand(rng, 1:16)
        A = [rand(rng) < 0.3 ? 2 * rand(rng) : 0.0 for i in 1:n, j in 1:n]
        rand(rng) < 0.7 && (A += I)
        rand(rng) < 0.3 && (A = A[randperm(rng, n), :])
        S = sparse(A)
        if rand(rng) < 0.3 && nnz(S) > 0
            S.nzval[1] = 0.0                       # a stored zero
            A = Matrix(S)
        end
        @test permanent_bounds(A) === permanent_bounds(S)
        b1, b2 = bethe_permanent(A), bethe_permanent(S)
        @test b2.beliefs isa SparseMatrixCSC && Matrix(b2.beliefs) == b1.beliefs
        @test isequal((b1.logbethe, b1.loglower, b1.logupper, b1.gap, b1.girths),
                      (b2.logbethe, b2.loglower, b2.logupper, b2.gap, b2.girths))
        if b1.loglower > -Inf
            s1, s2 = MP.sinkhorn(A), MP.sinkhorn(S)
            @test s2.S isa SparseMatrixCSC && Matrix(s2.S) == s1.S && s1.logr == s2.logr
        end
        @test MP.dominance(A) == MP.dominance(S)
        for prop in (:sinkhorn, :bp)
            r1 = permanent_estimate(A; method = :sis, proposal = prop, nsamples = 200, seed = t,
                                    marginals = true)
            r2 = permanent_estimate(S; method = :sis, proposal = prop, nsamples = 200, seed = t,
                                    marginals = true)
            @test same_estimate(r1, r2)
        end
        signed = rand(rng) < 0.25
        B = signed ? A .- 0.3 .* (A .> 0) .* (rand(rng, n, n) .< 0.3) : A
        mw = rand(rng, (1.0, 1e10))
        est(M) = try
            permanent_estimate(M; method = :auto, maxwork = mw, nsamples = 200, seed = t,
                               marginals = !signed)
        catch e
            e isa ArgumentError || rethrow()
            e.msg                                  # a refusal: the same for both
        end
        r1, r2 = est(B), est(sparse(B))
        @test r1 isa String ? r1 == r2 : same_estimate(r1, r2)
    end
    # The sparse walk: per-row tables, the same estimator (it covers the exact value),
    # different samples from the dense walk.
    zs = Float64[]
    for t in 1:40
        n = rand(rng, 6:14)
        A = [i == j ? 3 + rand(rng) : (rand(rng) < 0.3 ? 0.3 * randn(rng) : 0.0) for i in 1:n, j in 1:n]
        r = permanent_estimate(sparse(A); method = :walk, nsamples = 20_000, seed = t)
        push!(zs, (r.logvalue - logpermanent(A)[1]) / r.logstderr)
    end
    @test count(z -> abs(z) < 4, zs) >= 39 && abs(sum(zs) / length(zs)) < 1
    @test permanent_estimate(sparse([2.0 0; 0 3]); method = :walk, nsamples = 10, seed = 1).logvalue ≈ log(6)
    @test permanent_estimate(sparse([1.0 0; 1 0]); method = :walk, nsamples = 10, seed = 1).logvalue == -Inf
    Wc = sparse(ComplexF64[i == j ? 2 : (abs(i - j) == 1 ? 0.3im : 0) for i in 1:10, j in 1:10])
    r = permanent_estimate(Wc; method = :walk, nsamples = 50_000, seed = 2)
    @test abs(r.estimate - permanent(Matrix(Wc))) < 4 * r.stderr + 1e-12
    # Refusals name the cause, as for dense input.
    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError" end
    @test occursin("finite", msg(() -> permanent_bounds(sparse([1.0 NaN; 0 1]))))
    @test occursin("non-negative", msg(() -> bethe_permanent(sparse([1.0 -1; 0 1]))))
    @test occursin("finite", msg(() -> permanent_estimate(sparse([1.0 Inf; 0 1]); method = :walk)))
    @test occursin("finite", msg(() -> MP.dominance(sparse([1.0 Inf; 0 1]))))
    # Memory proportional to the nonzeros at n = 10⁵ (one dense copy would be 80 GB).
    n = 100_000
    T3 = spdiagm(0 => 4 .+ rand(rng, n), 1 => rand(rng, n - 1), -1 => rand(rng, n - 1))
    for f in (() -> bethe_permanent(T3; maxiter = 20), () -> permanent_bounds(T3; maxiter = 20),
              () -> MP.sinkhorn(T3; maxiter = 20), () -> MP.dominance(T3),
              () -> permanent_estimate(T3; method = :walk, nsamples = 1000, seed = 1))
        @test (@allocated f()) < 4000 * nnz(T3)
    end
    # :auto on a block above SPARSE_PLAN_MAX rows never makes it dense: walk when
    # dominant, else SIS, each with its certified bracket.
    m = MP.SPARSE_PLAN_MAX + 50
    D = spdiagm(0 => 5 .+ rand(rng, m), 1 => rand(rng, m - 1), -1 => rand(rng, m - 1))
    r = permanent_estimate(D; method = :auto, nsamples = 2000, seed = 1)
    @test r.method === :walk && r.status === :ok && r.loglower <= r.logvalue <= r.logupper
    G = spdiagm(0 => 1 .+ rand(rng, m), 1 => 1 .+ rand(rng, m - 1), -1 => 1 .+ rand(rng, m - 1))
    r = permanent_estimate(G; method = :auto, nsamples = 50, seed = 1, marginals = true)
    @test r.method === :sis && r.marginals isa SparseMatrixCSC && r.status === :ok
    @test all(x -> isapprox(x, 1; atol = 1e-8), sum(r.marginals; dims = 2))
    Sg = spdiagm(0 => 1 .+ rand(rng, m), 1 => -1 .- rand(rng, m - 1), -1 => 1 .+ rand(rng, m - 1))
    @test occursin("not made dense", msg(() -> permanent_estimate(Sg; method = :auto, seed = 1)))
end

@testset "degenerate walk samples and dominance" begin
    MP = MatrixPermanents
    # Issue #7: with too few samples, no walk closes a cycle and every sample is 0. The
    # spread is then 0, but the value is not exact: logstderr is Mann's bound √(E|X|²/N)
    # and the status says so. The matrix is the issue's family (n = 30, density 0.3,
    # I + 0.3 A / radius), from a fixed generator.
    rng = Xoshiro(13)
    A = [i != j && rand(rng) < 0.3 ? rand(rng) : 0.0 for i in 1:30, j in 1:30]
    M = I + (0.3 / min(maximum(sum(A; dims = 2)), maximum(sum(A; dims = 1)))) * A
    lp = logpermanent(M)[1]
    w = permanent_estimate(M; method = :walk, nsamples = 2000, seed = 1)
    d = MP.dominance(M)
    @test w.status === :degenerate_samples && w.logvalue == 0
    @test w.logstderr ≈ sqrt(MP._walk_second_moment(30, d.mu) / 2000)
    @test abs(w.logvalue - lp) < w.logstderr
    @test w.stderr ≈ abs(w.estimate) * w.logstderr
    w = permanent_estimate(M; method = :walk, nsamples = 10^5, seed = 1)
    @test w.status === :ok && 0 < w.logstderr < 0.01
    # The bracket violation outranks it under :auto; without one, :auto keeps it.
    a = permanent_estimate(M; method = :auto, maxwork = 1, nsamples = 2000, seed = 1)
    @test a.status === :below_certified_lower_bound
    r = MP._with_bracket(permanent_estimate(M; method = :walk, nsamples = 2000, seed = 1), -1.0, 1.0)
    @test r.status === :degenerate_samples
    # An exact walk (one nonzero per row, μ = Inf) keeps its zero standard error.
    e = permanent_estimate([2.0 0; 0 3]; method = :walk, nsamples = 10, seed = 1)
    @test e.status === :ok && e.logstderr == 0 && e.logvalue ≈ log(6)

    # Issue #4: the dominance factor alone, as the walk uses it.
    d = MP.dominance([4.0 1 1; 1 4 1; 0 1 4])
    @test d.mu == 2.0 && d.perm == [1, 2, 3] && !d.transposed
    @test MP.dominance([1.0 2; 3 4]) == (; mu = 0.0, perm = nothing, transposed = false)
    @test MP.dominance([2.0 0; 0 3]).mu == Inf
    T = [5.0 3 3; 0 5 0; 0 0 5]                       # rows: μ = 5/6; columns: 5/3
    d = MP.dominance(T)
    @test d.transposed && d.mu ≈ 5 / 3 && d.perm == [1, 2, 3]
    @test MP.dominance(T).mu == first(MP._best_dominance(T))
    @test MP.dominance([1 0; 2 5]).mu == 2.5             # integers; transposed is better
    @test MP.dominance(ComplexF64[3im 1; 1 -3]).mu ≈ 3
    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError" end
    @test occursin("square", msg(() -> MP.dominance(ones(2, 3))))
    @test occursin("finite", msg(() -> MP.dominance([1.0 NaN; 0 1])))
    @test occursin("element type", msg(() -> MP.dominance(fill("a", 2, 2))))
    # `public` and `Base.ispublic` arrived in Julia 1.11.
    @test !isdefined(Base, :ispublic) || Base.ispublic(MatrixPermanents, :dominance)
end

@testset "permanent_estimate" begin
    MP = MatrixPermanents
    rng = Xoshiro(20261211)
    # The built-in generator is xoshiro256++: the same stream as Random.Xoshiro from the
    # same state.
    st = MP._xoshiro_stream(UInt64(42), 7)
    ours = let s = st, o = UInt64[]
        for _ in 1:20
            v, s = MP._xoshiro_next(s)
            push!(o, v)
        end
        o
    end
    rx = Xoshiro(st...)
    @test ours == [rand(rx, UInt64) for _ in 1:20]
    # Pinned: the stream, and so the result, depends only on the seed.
    A3 = [1.0 2 3; 4 5 6; 7 8 10]
    r3 = permanent_estimate(A3; nsamples = 1000, seed = 2026)
    @test r3.estimate == 437.656 && r3.stderr == 32.511302072147565 && r3.seed == 2026
    @test abs(r3.estimate - permanent(A3)) < 3r3.stderr
    # Unbiased: within 5 standard errors of the exact value.
    fourier(n) = [cispi(2 * (j - 1) * (k - 1) / n) / sqrt(n) for j in 1:n, k in 1:n]
    for n in 4:2:14
        for A in (randn(rng, n, n), randn(rng, ComplexF64, n, n), rand(rng, n, n), fourier(n))
            r = permanent_estimate(A; nsamples = 20_000, seed = n)
            @test abs(r.estimate - permanent(A)) <= 5r.stderr
            @test r.bound >= r.stderr && r.nsamples == 20_000 && r.conf == 0.99
            @test typeof(r.estimate) == (eltype(A) <: Complex ? ComplexF64 : Float64)
        end
    end
    # Coverage over 200 seeds: the Hoeffding interval always (at least 99 %), the
    # ±2 stderr interval about 95 % of the time.
    C = randn(rng, 10, 10)
    pc = permanent(C)
    rs = [permanent_estimate(C; nsamples = 4096, seed = s) for s in 1:200]
    @test count(r -> abs(r.estimate - pc) <= r.bound, rs) >= 198
    @test 180 <= count(r -> abs(r.estimate - pc) <= 2r.stderr, rs) <= 199
    # Bitwise identical for any number of threads.
    D = randn(rng, ComplexF64, 16, 16)
    @test permanent_estimate(D; nsamples = 50_000, seed = 5, threads = false) ===
          permanent_estimate(D; nsamples = 50_000, seed = 5)
    # A run without a seed reports the one it drew, which repeats it.
    r = permanent_estimate(D; nsamples = 5000)
    @test permanent_estimate(D; nsamples = 5000, seed = r.seed) === r
    # atol: the number of samples is chosen so that the bound meets it.
    J = ones(12, 12) ./ 12
    r = permanent_estimate(J; atol = 2e-3, seed = 1)
    @test r.bound <= 2e-3 && abs(r.estimate - permanent(J)) <= r.bound
    @test_throws ArgumentError permanent_estimate(randn(rng, 40, 40) .* 10; atol = 1e-12)
    # Integers become Float64; the 0 × 0, 1 × 1, zero-row and zero-column cases are exact.
    r = permanent_estimate(rand(rng, 0:1, 8, 8); nsamples = 10_000, seed = 1)
    @test r.estimate isa Float64
    @test permanent_estimate(zeros(0, 0)).estimate == 1.0
    @test permanent_estimate(fill(3.5 + 1im, 1, 1)).estimate == 3.5 + 1im
    Z = randn(rng, 6, 6)
    Z[3, :] .= 0
    @test permanent_estimate(Z).estimate === 0.0 && permanent_estimate(Z).stderr == 0
    @test permanent_estimate(permutedims(Z)).estimate === 0.0
    # Large n: the scaling keeps the products in range, the bound is finite.
    H = randn(rng, 200, 200) ./ sqrt(200)
    r = permanent_estimate(H; nsamples = 2000, seed = 1)
    @test isfinite(r.estimate) && isfinite(r.stderr) && isfinite(r.bound) && r.bound > r.stderr
    # Refusals name the cause.
    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError" end
    @test occursin("square", msg(() -> permanent_estimate(randn(rng, 3, 4))))
    @test occursin("BigFloat", msg(() -> permanent_estimate(big.(randn(rng, 3, 3)))))
    @test occursin("finite", msg(() -> permanent_estimate([1.0 NaN; 2 3])))
    @test occursin("at least 2", msg(() -> permanent_estimate(C; nsamples = 1)))
    @test occursin("not both", msg(() -> permanent_estimate(C; nsamples = 10, atol = 1.0)))
    @test occursin("conf", msg(() -> permanent_estimate(C; conf = 1.0)))
    @test occursin("not supported", msg(() -> permanent_estimate(GF7.(rand(rng, 0:6, 3, 3)))))
end

@testset "walk estimator, PermanentEstimate and :auto" begin
    MP = MatrixPermanents
    rng = Xoshiro(20261213)
    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError" end
    # A random μ-diagonally dominant matrix with its columns permuted (π ≠ identity).
    function dominant(rng, n, μ; cplx = false)
        A = cplx ? randn(rng, ComplexF64, n, n) : rand(rng, n, n)
        for i in 1:n
            A[i, i] = 0
            A[i, :] ./= sum(abs, A[i, :]) * μ
            A[i, i] = cplx ? cispi(2rand(rng)) : 1.0
        end
        return A[:, randperm(rng, n)]
    end
    # Pinned: the result depends only on the matrix, the keywords and the seed. μ is that of
    # the transpose here (columns 2.4, rows 2).
    A3 = [4.0 1 0.5; 0.5 3 1; 1 0.25 5]
    r = permanent_estimate(A3; method = :walk, nsamples = 1000, seed = 2026)
    @test r isa MP.PermanentEstimate{Float64}
    @test r.logvalue == 4.201344562222101 && r.logstderr == 0.011898216991111214
    @test r.mu ≈ 2.4 && r.method === :walk && r.regime === :dominant && r.phase == 1.0
    @test r.nsamples == 1000 && r.seed == 2026 && r.status === :ok
    @test (r.loglower, r.logupper) == (-Inf, Inf) && r.blocks === nothing
    @test abs(r.logvalue - logpermanent(A3)[1]) < 3r.logstderr
    @test r.estimate ≈ exp(r.logvalue) && r.stderr ≈ r.estimate * r.logstderr
    @test MP.plan(A3).mu ≈ 2.4
    Bc = [1 0.2im 0.1; 0.3 -1 0.1im; 0.1 0.2 1im]
    q = permanent_estimate(Bc; method = :walk, nsamples = 1000, seed = 7)
    @test q.logvalue == -0.01725 && q.phase == -0.0647047647466435 - 0.9979044510468332im
    lB, sB = logpermanent(Bc)
    @test abs(q.logvalue - lB) < 3q.logstderr && abs(q.phase - sB) < 0.01
    # Acceptance: over 500 seeds the exact value lies within 4 standard errors at least
    # 99 % of the time, the mean of the estimates is unbiased, and the second moment of
    # one sample is below Mann's bound n²(μ² + 1)/(4(μ² - 1)²) (Lemma 4).
    for μ in (1.1, 1.25, 1.5, 2.0, 4.0), cplx in (false, true)
        n = 16
        A = dominant(rng, n, μ; cplx)
        l = logpermanent(A)[1]
        rs = [permanent_estimate(A; method = :walk, nsamples = 2000, seed = s, mumin = 1.05,
                                 threads = false) for s in 1:500]
        @test count(r -> abs(r.logvalue - l) <= 4r.logstderr, rs) >= 495
        v = [r.logvalue for r in rs]
        @test abs(sum(v) / 500 - l) <= 4 * sqrt(sum(abs2, v .- sum(v) / 500) / 499 / 500)
        μA, π, Bd = MP._best_dominance(A)
        @test μA ≈ μ
        m2 = MP._walk_estimate(Bd, π, 100_000, UInt64(1), true)[5]
        @test m2 <= MP._walk_second_moment(n, μA)
    end
    # I + λA (zero diagonal, non-negative A): μ = 1 / (λ r(A)) with r the smaller of the
    # largest row sum and the largest column sum.
    for λ in (0.05, 0.1, 0.2)
        A = rand(rng, 20, 20) .* (rand(rng, 20, 20) .< 0.3)
        foreach(i -> A[i, i] = 0, 1:20)
        M = [i == j ? 1.0 : 0.0 for i in 1:20, j in 1:20] .+ λ .* A
        rA = min(maximum(sum(A; dims = 2)), maximum(sum(A; dims = 1)))
        @test MP._best_dominance(M)[1] ≈ 1 / (λ * rA)
        if 1 / (λ * rA) >= 1.25
            r = permanent_estimate(M; method = :walk, nsamples = 20_000, seed = 1)
            @test abs(r.logvalue - logpermanent(M)[1]) <= 4r.logstderr
        end
    end
    # rtol: Chebyshev with Lemma 4; at conf = 5/6 this is Mann's Theorem 5,
    # N = ⌈6 n² ε⁻² (μ² + 1)/(μ² - 1)²⌉.
    D = dominant(rng, 12, 2.0)
    μD = MP._best_dominance(D)[1]
    r = permanent_estimate(D; method = :walk, rtol = 0.1, conf = 5 / 6, seed = 1)
    @test abs(r.nsamples - 6 * 12^2 * (μD^2 + 1) / ((μD^2 - 1)^2 * 0.1^2)) <= 1
    @test r.conf == 5 / 6 && abs(r.estimate - exp(logpermanent(D)[1])) <= r.bound
    @test permanent_estimate(D; method = :walk, rtol = 0.1, seed = 1).nsamples > 16r.nsamples
    # Bitwise identical for any number of threads, and repeatable from the drawn seed.
    @test permanent_estimate(D; method = :walk, nsamples = 30_000, seed = 3, threads = false) ===
          permanent_estimate(D; method = :walk, nsamples = 30_000, seed = 3)
    r = permanent_estimate(D; method = :walk, nsamples = 5000)
    @test permanent_estimate(D; method = :walk, nsamples = 5000, seed = r.seed) === r
    # Exact cases and refusals.
    @test permanent_estimate(zeros(0, 0); method = :walk).logvalue == 0.0
    @test permanent_estimate(fill(-2.0, 1, 1); method = :walk).estimate == -2.0
    Z = copy(D); Z[4, :] .= 0
    @test permanent_estimate(Z; method = :walk).estimate == 0.0
    S11 = dominant(rng, 10, 1.1)
    @test occursin("mumin", msg(() -> permanent_estimate(S11; method = :walk)))
    @test permanent_estimate(S11; method = :walk, mumin = 1.05, nsamples = 100, seed = 1).mu ≈ 1.1
    @test occursin("permutation", msg(() -> permanent_estimate(ones(5, 5); method = :walk)))
    @test occursin("exceed 1", msg(() -> permanent_estimate(D; method = :walk, mumin = 1)))
    @test occursin("rtol", msg(() -> permanent_estimate(D; method = :walk, atol = 0.1)))
    @test occursin("atol", msg(() -> permanent_estimate(D; rtol = 0.1)))
    @test occursin("(0, 1]", msg(() -> permanent_estimate(D; method = :walk, rtol = 2)))
    @test occursin("not both", msg(() -> permanent_estimate(D; method = :walk, rtol = 0.1, nsamples = 10)))
    @test occursin("unknown method", msg(() -> permanent_estimate(D; method = :nope)))
    @test occursin("more than can be drawn",
                   msg(() -> permanent_estimate(dominant(rng, 200, 1.3); method = :walk, rtol = 1e-6)))
    # Gurvits' estimator keeps its values and gains the log-scale fields.
    g = permanent_estimate([1.0 2 3; 4 5 6; 7 8 10]; nsamples = 1000, seed = 2026)
    @test g.method === :gurvits && g.logvalue == log(437.656) && g.phase == 1.0
    @test g.logstderr ≈ g.stderr / 437.656 && g.regime === :general && isnan(g.mu)
    # :exact and :bethe.
    E = rand(rng, -3:3, 7, 7)
    e = permanent_estimate(E; method = :exact)
    @test (e.logvalue, e.phase) == logpermanent(E) && e.loglower == e.logupper == e.logvalue
    @test e.logstderr == 0 && e.seed === nothing && e.conf == 1
    N8 = rand(rng, 8, 8)
    b = permanent_estimate(N8; method = :bethe)
    lo, hi = permanent_bounds(N8)
    @test b.loglower == lo && b.logupper == hi && lo <= logpermanent(N8)[1] <= hi
    @test b.logvalue == clamp(bethe_permanent(N8).logbethe, lo, hi) && isnan(b.logstderr)
    @test abs(b.estimate - permanent(N8)) <= b.bound && b.conf == 1
    @test occursin("non-negative", msg(() -> permanent_estimate(randn(rng, 4, 4); method = :bethe)))
    # :auto, each branch: exact; walk (with a certified bracket for a non-negative block);
    # SIS, or Bethe without random methods; and none.
    a = permanent_estimate(rand(rng, 6, 6); method = :auto)
    @test a.method === :exact && length(a.blocks) == 1
    W = [i == j ? 1.0 : 0.01 for i in 1:40, j in 1:40]
    a = permanent_estimate(W; method = :auto, nsamples = 10^5, seed = 1)
    @test a.method === :walk && a.regime === :dominant && isfinite(a.loglower) && isfinite(a.logupper)
    @test a.loglower <= a.logvalue <= a.logupper && a.status === :ok
    @test MP.plan(W).regime === :dominant && MP.plan(W).mu ≈ 1 / 0.39
    a = permanent_estimate(N8; method = :auto, maxwork = 10, seed = 1)
    @test a.method === :sis && a.loglower <= logpermanent(N8)[1] <= a.logupper
    a = permanent_estimate(N8; method = :auto, maxwork = 10, allow_random = false)
    @test a.method === :bethe && a.loglower <= logpermanent(N8)[1] <= a.logupper
    @test permanent_estimate(W; method = :auto, allow_random = false).method === :bethe
    G = randn(rng, 12, 12)
    @test occursin("maxwork", msg(() -> permanent_estimate(G; method = :auto, maxwork = 10)))
    @test occursin("allow_random", msg(() -> permanent_estimate(dominant(rng, 12, 3.0; cplx = true);
                                                                method = :auto, maxwork = 10,
                                                                allow_random = false)))
    @test MP.plan(randn(rng, 40, 40)).regime === :general && MP.plan(rand(rng, 10, 10)).regime === :exact
    @test permanent_estimate([1 1 0; 1 1 0; 1 1 0]; method = :auto).estimate == 0
    @test permanent_estimate(zeros(0, 0); method = :auto).estimate == 1
    @test permanent_estimate(ones(Int, 4, 4); method = :auto).estimate ≈ 24   # exp(log 24)
    # A mixed matrix: an exact block, a dominant one and a general one (block triangular,
    # so the whole permanent is computable). Logs and bounds add, standard errors combine.
    B1, B2, B3 = rand(rng, 4, 4), dominant(rng, 12, 3.0), rand(rng, 10, 10)
    M = zeros(26, 26)
    M[1:4, 1:4] = B1; M[5:16, 5:16] = B2; M[17:26, 17:26] = B3
    M[1:4, 5:26] = rand(rng, 4, 22)                         # on no perfect matching
    a = permanent_estimate(M; method = :auto, maxwork = 5000, nsamples = 20_000, seed = 2)
    @test [p.method for p in a.blocks] == [:exact, :walk, :sis]
    @test a.method === :mixed && a.regime === :general && a.mu == a.blocks[2].mu
    @test a.logvalue ≈ sum(p.logvalue for p in a.blocks)
    @test a.loglower ≈ sum(p.loglower for p in a.blocks) && a.logupper ≈ sum(p.logupper for p in a.blocks)
    @test a.logstderr ≈ hypot(a.blocks[2].logstderr, a.blocks[3].logstderr)
    @test a.nsamples == 40_000 && a.seed == 2 && a.ess == a.blocks[3].ess
    @test isfinite(a.loglower) && a.loglower <= logpermanent(M)[1] <= a.logupper
    @test abs(a.logvalue - logpermanent(M)[1]) <= 4a.logstderr
    @test isnan(a.bound)                                     # two sampled blocks
    a = permanent_estimate(M; method = :auto, maxwork = 5000, nsamples = 20_000, seed = 2,
                           allow_random = false)
    @test [p.method for p in a.blocks] == [:exact, :bethe, :bethe]
    @test MP.plan(M).regime === :exact                       # at the default maxwork
    # Signed: exact block times a walk block, within 4 standard errors of the exact value,
    # with the walk block's relative half-width.
    S = zeros(ComplexF64, 16, 16)
    S[1:4, 1:4] = randn(rng, ComplexF64, 4, 4); S[5:16, 5:16] = dominant(rng, 12, 2.0; cplx = true)
    a = permanent_estimate(S; method = :auto, maxwork = 5000, nsamples = 50_000, seed = 4)
    lS, sS = logpermanent(S)
    @test [p.method for p in a.blocks] == [:exact, :walk]
    @test abs(a.logvalue - lS) <= 4a.logstderr && abs(a.phase - sS) < 0.05
    @test a.bound / abs(a.estimate) ≈ a.blocks[2].bound / abs(a.blocks[2].estimate)
    # Two samples can put a sampled estimate outside the certified bracket: the status says
    # so, the bracket is unchanged.
    W2 = [i == j ? 1.0 : 0.05 for i in 1:12, j in 1:12]
    rs = [permanent_estimate(W2; method = :auto, maxwork = 10, nsamples = 2, seed = s) for s in 1:100]
    out = filter(r -> r.status !== :ok, rs)
    @test !isempty(out) && all(rs) do r
        r.status === (r.logvalue < r.loglower ? :below_certified_lower_bound :
                      r.logvalue > r.logupper ? :above_certified_upper_bound : :ok)
    end
    @test all(r -> (r.loglower, r.logupper) == (rs[1].loglower, rs[1].logupper), rs)
    # show
    @test occursin("PermanentEstimate (method :walk", sprint(show, MIME"text/plain"(), r))
    t = sprint(show, MIME"text/plain"(), permanent_estimate(M; method = :auto, maxwork = 5000,
                                                             nsamples = 1000, seed = 2))
    @test occursin("block 3: PermanentEstimate (method :sis", t) && occursin("certified", t)
    @test occursin("ESS", t)
    @test occursin("regime", sprint(show, MIME"text/plain"(), MP.plan(W)))
end

@testset "SIS with belief-propagation proposals (proposal = :bp)" begin
    MP = MatrixPermanents
    rng = Xoshiro(20261214)
    # Chen & Liu's Fig. 2a: a weighted 6-cycle whose matchings weigh U = 2 and V = 10.
    # The exact first-step probability of the heavier branch is 10/12; fractional BP with
    # γ = 3/4 gives 0.90 (their figure), as the closed form 1/(1 + 5^(-4/3)) predicts.
    C6 = [2.0 1 0; 0 1 10; 1 0 1]
    g = MP._sis_graph(C6)
    bp = MP._sis_bp_root(g, fill(0x01, length(g.w)))
    sc = [g.w[e] * bp.b0[e] * MP._bp_f(1 + g.w[e] * bp.a0[e] * bp.b0[e], 0x01) for e in g.rptr[1]:(g.rptr[2] - 1)]
    @test sc[2] / sum(sc) ≈ 1 / (1 + 5^(-4 / 3)) rtol = 1e-4
    @test sc[2] / sum(sc) ≈ 0.8952792878385298 rtol = 1e-6
    # Four-cycle scores: none on the 6-cycle (γ = 15/16), an isolated 4-cycle gets γ = 1/2.
    @test all(==(0x03), MP._sis_graph(C6; bp = true).bp.gam)
    @test [MP._bp_f(3.0, UInt8(c)) for c in 0:3] ≈ 3.0 .^ (-(1 .- [1, 3/4, 1/2, 15/16]) ./ 2)
    @test all(==(0x02), MP._sis_graph(rand(rng, 2, 2) .+ 0.1; bp = true).bp.gam)
    # With every γ = 1 the root beliefs are the Bethe beliefs.
    A = rand(rng, 10, 10)
    g = MP._sis_graph(A)
    bp = MP._sis_bp_root(g, zeros(UInt8, length(g.w)))
    β = zeros(10, 10)
    for e in eachindex(g.w)
        t = g.w[e] * bp.a0[e] * bp.b0[e]
        β[g.erow[e], g.ecol[e]] = t / (1 + t)
    end
    @test maximum(abs.(β .- bethe_permanent(A).beliefs)) < 1e-4
    # Blocks of at most 12 rows are finished exactly: no variance.
    B4 = [1.0 2 0 1; 0 1 3 1; 2 0 1 1; 1 1 0 2]
    r = permanent_estimate(B4; method = :sis, proposal = :bp, nsamples = 100, seed = 1,
                           marginals = true)
    @test r.logvalue ≈ log(45) && r.logstderr < 1e-12 && r.ess ≈ 100
    @test r.marginals ≈ MP._exact_marginals(B4) atol = 0.2     # sampled matchings, not exact
    # Coverage and unbiasedness on a sparse 24 × 24 block (exact value known).
    S = [abs(i - j) <= 2 || rand(rng) < 0.08 ? exp(randn(rng)) : 0.0 for i in 1:24, j in 1:24]
    lp = logpermanent(S)[1]
    zs = Float64[]
    ests = Float64[]
    for seed in 1:120
        r = permanent_estimate(S; method = :sis, proposal = :bp, nsamples = 200, seed)
        push!(zs, (r.logvalue - lp) / r.logstderr)
        push!(ests, exp(r.logvalue - lp))
        @test r.status === :ok && r.loglower <= lp <= r.logupper
    end
    @test count(z -> abs(z) <= 4, zs) >= 118
    m̄ = sum(ests) / length(ests)
    sd = sqrt(sum((ests .- m̄) .^ 2) / (length(ests) - 1))
    @test abs(m̄ - 1) < 4 * sd / sqrt(length(ests))
    # I + A/2 with a sparse A: with γ = 1 the root beliefs are the identity, where the exact
    # marginals of the diagonal are 0.73 to 0.86, and the estimates came out up to 10 % low.
    rng3 = Xoshiro(3)
    A = [i != j && (rand(rng3) < 0.2 || j == mod1(i + 1, 16)) ? rand(rng3) : 0.0 for i in 1:16, j in 1:16]
    M = I + A / 2
    g = MP._sis_graph(M)
    collapsed = MP._sis_bp_root(g, zeros(UInt8, length(g.w)))
    chosen = MP._sis_graph(M; bp = true).bp
    top(bp) = maximum(t / (1 + t) for t in g.w .* bp.a0 .* bp.b0)
    @test top(collapsed) > 0.9999 && top(chosen) < 0.98
    lm = logpermanent(M)[1]
    X = MP._exact_marginals(M)
    for seed in 1:20
        r = permanent_estimate(M; method = :sis, proposal = :bp, nsamples = 5000, seed, marginals = true)
        @test abs(r.logvalue - lm) < 4 * r.logstderr && r.logstderr < 0.02
        @test maximum(abs.(r.marginals .- X)) < 0.05
    end
    # Marginals against the exact ones.
    r = permanent_estimate(S; method = :sis, proposal = :bp, nsamples = 4000, seed = 3,
                           marginals = true)
    @test maximum(abs.(r.marginals .- MP._exact_marginals(S))) < 0.05
    @test all(sum(r.marginals; dims = 2) .≈ 1)
    # Thread-count invariance, and :auto (which uses :bp) agrees with :sis + :bp.
    @test permanent_estimate(S; method = :sis, proposal = :bp, nsamples = 600, seed = 9).logvalue ===
          permanent_estimate(S; method = :sis, proposal = :bp, nsamples = 600, seed = 9,
                             threads = false).logvalue
    big_ = [abs(i - j) <= 3 ? exp(randn(rng)) : 0.0 for i in 1:60, j in 1:60]
    a = permanent_estimate(big_; method = :auto, maxwork = 1e3, nsamples = 300, seed = 4)
    b = permanent_estimate(big_; method = :sis, proposal = :bp, nsamples = 300, seed = 4)
    c = permanent_estimate(big_; method = :auto, maxwork = 1e3, nsamples = 300, seed = 4,
                           proposal = :sinkhorn)
    @test a.method === :sis && a.logvalue === b.logvalue && a.logvalue !== c.logvalue
    # Exact blocks (at most 12 rows) on a tight certified bound are not flagged when
    # they fall below it by rounding only (issue #6): 20 of these 682 blocks did.
    rng2 = Xoshiro(7)
    flagged = 0
    for _ in 1:400
        n = rand(rng2, 2:8)
        A = [rand(rng2) < 0.5 ? rand(rng2) : 0.0 for i in 1:n, j in 1:n] + I
        e = permanent_estimate(A; method = :sis, proposal = :bp, nsamples = 10, seed = 1)
        flagged += count(b -> b.status !== :ok, e.blocks) + (e.status !== :ok)
    end
    @test flagged == 0
    @test MP._bracket_status(-6.938893903907228e-18, 0.0, 1.0) === :ok
    @test MP._bracket_status(-1e-12, 0.0, 1.0) === :below_certified_lower_bound
    @test MP._bracket_status(1.0 + 1e-12, 0.0, 1.0) === :above_certified_upper_bound
    # Refusals.
    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError" end
    @test occursin("unknown proposal", msg(() -> permanent_estimate(S; method = :sis, proposal = :nope)))
    @test occursin(":sis and :auto", msg(() -> permanent_estimate(S; method = :walk, proposal = :bp)))
end

@testset "sequential importance sampling (:sis)" begin
    MP = MatrixPermanents
    rng = Xoshiro(20261214)
    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError" end
    # Pinned: per = 45.
    A4 = [1.0 2 0 1; 0 1 3 1; 2 0 1 1; 1 1 0 2]
    r = permanent_estimate(A4; method = :sis, nsamples = 1000, seed = 2026)
    @test r isa MP.PermanentEstimate{Float64} && r.method === :sis && r.regime === :general
    @test r.logvalue == 3.7715181544899004 && r.logstderr == 0.01728509793341076
    @test r.ess == 770.1337000722515 && r.nsamples == 1000 && r.seed == 2026
    @test abs(r.logvalue - log(45)) <= 3r.logstderr && r.loglower <= log(45) <= r.logupper
    @test r.status === :ok && r.phase == 1.0 && isnan(r.bound) && r.marginals === nothing
    # Coverage: the exact value within 4 standard errors over 300 seeds, on dense, sparse
    # weighted and 0/1 matrices.
    for A in (rand(rng, 10, 10),
              (rand(rng, 16, 16) .< 0.25) .* rand(rng, 16, 16) .+ [i == j for i in 1:16, j in 1:16],
              Float64.((rand(rng, 18, 18) .< 0.2) .| [i == j || j == mod1(i + 1, 18) for i in 1:18, j in 1:18]))
        l = logpermanent(A)[1]
        rs = [permanent_estimate(A; method = :sis, nsamples = 500, seed = s, threads = false)
              for s in 1:300]
        @test count(r -> abs(r.logvalue - l) <= 4r.logstderr, rs) >= 297
        @test all(r -> r.status === :ok && r.loglower <= l <= r.logupper, rs)
    end
    # Unbiased: the mean of the estimates over 4000 runs of 50 trajectories each.
    B = rand(rng, 8, 8) .* (rand(rng, 8, 8) .< 0.5) .+ [i == j for i in 1:8, j in 1:8]
    es = [permanent_estimate(B; method = :sis, nsamples = 50, seed = s, threads = false).estimate
          for s in 1:4000]
    m = sum(es) / 4000
    @test abs(m - permanent(B)) <= 4 * sqrt(sum(abs2, es .- m) / 3999 / 4000)
    # Self-normalised edge marginals against the exact a_ij per(A_ij) / per(A).
    A = (rand(rng, 18, 18) .< 0.3) .* rand(rng, 18, 18) .+ [i == j for i in 1:18, j in 1:18]
    r = permanent_estimate(A; method = :sis, nsamples = 50_000, seed = 2, marginals = true)
    @test maximum(abs, r.marginals .- A .* permanent_minors(A) ./ permanent(A)) < 0.03
    @test all(x -> isapprox(x, 1; atol = 1e-12), sum(r.marginals; dims = 2))
    @test all(r.marginals[A .== 0] .== 0)
    # The same on any number of threads.
    x = permanent_estimate(A; method = :sis, nsamples = 3000, seed = 5, threads = false, marginals = true)
    y = permanent_estimate(A; method = :sis, nsamples = 3000, seed = 5, marginals = true)
    @test x.logvalue === y.logvalue && x.logstderr === y.logstderr && x.ess === y.ess &&
          x.marginals == y.marginals
    # Blocks: a permuted block-diagonal matrix is estimated block by block.
    P = zeros(40, 40)
    for s in (1, 21)
        P[s:s+19, s:s+19] = Float64.(rand(rng, 20, 20) .> 0.6) .+ [i == j for i in 1:20, j in 1:20]
    end
    P = min.(P, 1.0)[randperm(rng, 40), randperm(rng, 40)]
    r = permanent_estimate(P; method = :sis, nsamples = 5000, seed = 1, marginals = true)
    @test length(r.blocks) >= 2 && abs(r.logvalue - logpermanent(P)[1]) <= 4r.logstderr
    @test r.ess == minimum(b.ess for b in r.blocks if !isnan(b.ess))
    @test all(x -> isapprox(x, 1; atol = 1e-12), sum(r.marginals; dims = 1))
    # Exact cases: no perfect matching, empty, triangular (blocks of size 1).
    @test permanent_estimate([1 1 0; 1 1 0; 1 1 0]; method = :sis).estimate == 0
    @test permanent_estimate(zeros(0, 0); method = :sis).estimate == 1
    t = permanent_estimate([1 2 0; 0 3 4; 0 0 5]; method = :sis, marginals = true)
    @test t.estimate ≈ 15 && t.loglower == t.logupper && t.marginals == [1 0 0; 0 1 0; 0 0 1]
    # :auto with marginals: an exact block and a sampled one.
    M = zeros(14, 14)
    M[1:4, 1:4] = rand(rng, 4, 4); M[5:14, 5:14] = rand(rng, 10, 10); M[1:4, 5:14] .= 1
    a = permanent_estimate(M; method = :auto, maxwork = 5000, nsamples = 20_000, seed = 3,
                           marginals = true)
    @test [b.method for b in a.blocks] == [:exact, :sis]
    @test maximum(abs, a.marginals .- M .* permanent_minors(M) ./ permanent(M)) < 0.03
    @test a.marginals[1:4, 1:4] ≈ M[1:4, 1:4] .* permanent_minors(M[1:4, 1:4]) ./ permanent(M[1:4, 1:4])
    # Refusals.
    @test occursin("non-negative", msg(() -> permanent_estimate(randn(rng, 5, 5); method = :sis)))
    @test occursin("nsamples", msg(() -> permanent_estimate(A4; method = :sis, rtol = 0.1)))
    @test occursin("marginals", msg(() -> permanent_estimate(A4; method = :walk, marginals = true)))
end

@testset "sample_permutations" begin
    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError" end
    rng = Xoshiro(20261230)
    draw(A; kw...) = (S = Tuple{Vector{Int}, Float64}[];
                      r = sample_permutations((σ, l) -> push!(S, (copy(σ), l)), A; kw...); (r, S))
    allperms(v) = isempty(v) ? [Int[]] : [[x; p] for x in v for p in allperms(filter(!=(x), v))]
    weight(A, p) = prod(A[i, p[i]] for i in eachindex(p); init = 1.0)
    # The same trajectories as permanent_estimate: the same estimate and marginals, on one
    # block, for a number of samples that is not a multiple of the block length.
    S24 = [abs(i - j) <= 2 || rand(rng) < 0.08 ? exp(randn(rng)) : 0.0 for i in 1:24, j in 1:24]
    for proposal in (:sinkhorn, :bp)
        r, S = draw(S24; nsamples = 700, seed = 5, proposal)
        e = permanent_estimate(S24; method = :sis, nsamples = 700, seed = 5, proposal, marginals = true)
        @test length(e.blocks) == 1
        @test r.logvalue ≈ e.logvalue && r.logstderr ≈ e.logstderr && r.ess ≈ e.ess
        @test (r.loglower, r.logupper, r.nsamples, r.seed) == (e.loglower, e.logupper, 700, 5)
        P = zeros(24, 24)
        for (σ, l) in S, i in 1:24
            P[i, σ[i]] += exp(l - e.logvalue)
        end
        @test P ./ sum(exp(l - e.logvalue) for (_, l) in S) ≈ e.marginals
    end
    # Each weight is w(σ)/q(σ): a dense 5 × 5 block is finished exactly by :bp, so every
    # weight is the permanent and σ has its exact distribution (χ² with 119 degrees of freedom).
    A = rand(rng, 5, 5) .+ 0.2
    r, S = draw(A; nsamples = 60_000, seed = 1)
    @test all(l ≈ log(permanent(A)) for (_, l) in S) && r.ess ≈ 60_000
    seen = Dict{Vector{Int}, Int}()
    foreach(((σ, _),) -> seen[σ] = get(seen, σ, 0) + 1, S)
    χ2 = sum((get(seen, p, 0) - w)^2 / w for p in allperms(1:5)
             for w in (60_000 * weight(A, p) / permanent(A),))
    @test abs(χ2 - 119) < 5 * sqrt(2 * 119)
    # Three permuted blocks (3, 4 and 1 rows), with entries on no perfect matching: any
    # function of the whole permutation, with both proposals.
    M = zeros(8, 8)
    M[1:3, 1:3] = rand(rng, 3, 3); M[4:7, 4:7] = rand(rng, 4, 4); M[8, 8] = 2.5; M[1:3, 4:8] .= 1
    M = M[randperm(rng, 8), randperm(rng, 8)]
    h(σ) = count(i -> σ[i] == i, 1:8) + 2.0 * (σ[1] < σ[5]) * σ[3]
    exact = sum(h(p) * weight(M, p) for p in allperms(1:8))
    for proposal in (:sinkhorn, :bp)
        r, S = draw(M; nsamples = 20_000, seed = 3, proposal)
        x = [h(σ) * exp(l) for (σ, l) in S]
        m = sum(x) / 20_000
        @test abs(m - exact) < 4 * sqrt(sum(abs2, x .- m) / 20_000^2)
        @test all(isperm(σ) && weight(M, σ) > 0 for (σ, _) in S)
        @test abs(r.logvalue - log(permanent(M))) < max(4 * r.logstderr, 1e-12)
        @test r.loglower <= log(permanent(M)) <= r.logupper && r.status === :ok
        @test r.estimate ≈ sum(exp(l) for (_, l) in S) / 20_000
    end
    # Failed trajectories are not passed on, but count in the mean.
    F = Float64.([i == j || j == mod1(i + 1, 18) || rand(rng) < 0.12 for i in 1:18, j in 1:18])
    r, S = draw(F; nsamples = 5000, seed = 1, proposal = :sinkhorn)
    @test all(isfinite(l) for (_, l) in S) && r.estimate ≈ sum(exp(l) for (_, l) in S) / 5000
    @test length(S) == round(Int, 5000 * MP._sis_estimate(MP._sis_graph(F), 5000, UInt64(1), false, false).pmatch)
    # The same samples in the same order on any number of threads, and for sparse input.
    a = draw(S24; nsamples = 1500, seed = 8)
    b = draw(S24; nsamples = 1500, seed = 8, threads = false)
    c = draw(sparse(S24); nsamples = 1500, seed = 8)
    @test a[2] == b[2] == c[2] && a[1].logvalue === b[1].logvalue === c[1].logvalue
    # `f` may change σ, and its errors reach the caller.
    d = Vector{Int}[]
    sample_permutations((σ, l) -> (push!(d, copy(σ)); fill!(σ, 0)), S24; nsamples = 1500, seed = 8)
    @test d == first.(a[2])
    @test_throws "stop here" sample_permutations((σ, l) -> error("stop here"), S24; seed = 1)
    # No choice, no permutation, no rows; weights beyond the range of Float64.
    r, S = draw([1 2 0; 0 3 4; 0 0 5]; nsamples = 3)
    @test r.estimate ≈ 15 && r.loglower ≈ r.logupper ≈ log(15) && first.(S) == fill([1, 2, 3], 3)
    r, S = draw([1 1 0; 1 1 0; 1 1 0])
    @test r.estimate == 0 && isempty(S)
    r, S = draw(zeros(0, 0); nsamples = 2)
    @test r.estimate == 1 && S == fill((Int[], 0.0), 2)
    r, S = draw(fill(1e200, 6, 6); nsamples = 100, seed = 1)
    @test r.logvalue ≈ 6 * log(1e200) + log(720) && r.estimate == Inf && all(l ≈ r.logvalue for (_, l) in S)
    # Refusals.
    none(σ, l) = nothing
    @test occursin("non-negative", msg(() -> sample_permutations(none, [1.0 -1; 1 1])))
    @test occursin("square", msg(() -> sample_permutations(none, ones(2, 3))))
    @test occursin("at least 2", msg(() -> sample_permutations(none, ones(2, 2); nsamples = 1)))
    @test occursin("unknown proposal", msg(() -> sample_permutations(none, ones(2, 2); proposal = :nope)))
end

@testset "hafnian, loop hafnian and permanental polynomial" begin
    rng = Xoshiro(20261215)
    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "not an ArgumentError" end
    # Brute force: expand along the first remaining vertex (and its loop).
    function bf(A, loops)
        rec(rem) = begin
            isempty(rem) && return one(eltype(A))
            i, rest = rem[1], rem[2:end]
            s = loops ? A[i, i] * rec(rest) : zero(eltype(A))
            for (k, j) in enumerate(rest)
                s += A[i, j] * rec([rest[1:k-1]; rest[k+1:end]])
            end
            s
        end
        rec(collect(1:size(A, 1)))
    end
    for n in 0:10, T in (Int, Rational{Int}, Complex{Int}, Float64, ComplexF64)
        X = T === Rational{Int} ? rand(rng, -3:3, n, n) .// rand(rng, 1:3, n, n) :
            T === Complex{Int} ? complex.(rand(rng, -3:3, n, n), rand(rng, -3:3, n, n)) :
            T === Int ? rand(rng, -3:3, n, n) : randn(rng, T, n, n)
        A = X + transpose(X)
        for (f, loops) in ((hafnian, false), (loop_hafnian, true))
            v, b = f(A), bf(A, loops)
            if T <: Union{Float64, ComplexF64}
                @test isapprox(v, b; rtol = 1e-9, atol = 1e-9) && v isa T
            else
                @test v == b && v isa MatrixPermanents._result_type(T)
            end
        end
    end
    # Closed forms: (2k - 1)!! perfect matchings of K_2k, the telephone numbers for the
    # matchings of K_n, and haf([0 W; Wᵀ 0]) = per(W).
    @test [hafnian(ones(Int, 2k, 2k)) for k in 0:6] == [1, 1, 3, 15, 105, 945, 10395]
    @test [loop_hafnian(ones(Int, n, n)) for n in 0:10] == [1, 1, 2, 4, 10, 26, 76, 232, 764, 2620, 9496]
    @test hafnian(ones(Int, 7, 7)) == 0
    W = rand(rng, -5:5, 7, 7); Z = zeros(Int, 7, 7)
    @test hafnian([Z W; transpose(W) Z]) == permanent(W)
    Wf = randn(rng, 8, 8)
    @test hafnian([zeros(8, 8) Wf; transpose(Wf) zeros(8, 8)]) ≈ permanent(Wf)
    @test hafnian(ones(Int, 20, 20)) == prod(1:2:19)                   # 19!! exactly
    @test hafnian(ones(30, 30)) ≈ prod(1.0:2:29)
    # Overflow is named; the wide form computes it.
    @test_throws OverflowError hafnian(fill(1000, 20, 20))
    @test hafnian(BigInt, fill(1000, 20, 20)) == big(1000)^10 * prod(big(1):2:19)
    # The same on any number of threads.
    S = randn(rng, ComplexF64, 24, 24); S = S + transpose(S)
    @test hafnian(S; threads = false) === hafnian(S) && loop_hafnian(S; threads = false) === loop_hafnian(S)
    # Refusals.
    @test occursin("symmetric", msg(() -> hafnian([1 2; 3 4])))
    @test occursin("square", msg(() -> loop_hafnian(ones(2, 3))))
    @test occursin("not supported", msg(() -> hafnian(GF7.(ones(Int, 4, 4)))))
    # Permanental polynomial: c_k is the sum of the k × k principal sub-permanents.
    subsets(n, k) = k == 0 ? [Int[]] : [[s; j] for j in k:n for s in subsets(j - 1, k - 1)]
    for A in (rand(rng, -2:2, 6, 6), rand(rng, -3:3, 5, 5) .// rand(rng, 1:4, 5, 5),
              complex.(rand(rng, -2:2, 5, 5), rand(rng, -2:2, 5, 5)))
        n = size(A, 1)
        c = permanental_polynomial(A)
        @test c == [k == 0 ? 1 : sum(permanent(A[s, s]) for s in subsets(n, k)) for k in 0:n]
        @test c[1] == 1 && c[2] == sum(A[i, i] for i in 1:n) && c[end] == permanent(A)
    end
    @test permanental_polynomial([1 2; 3 4]) == [1, 5, 10] && eltype(permanental_polynomial([1 2; 3 4])) == BigInt
    @test permanental_polynomial(zeros(Int, 0, 0)) == [1]
    @test permanental_polynomial(ones(Int, 8, 8)) == [binomial(8, k) * factorial(k) for k in 0:8]
    @test occursin("rationalize", msg(() -> permanental_polynomial(rand(rng, 3, 3))))
    @test occursin("square", msg(() -> permanental_polynomial(ones(Int, 2, 3))))
end

@testset "type stability (JET)" begin
    for A in (randn(6, 6), randn(ComplexF64, 6, 6), rand(0:1, 6, 6), rand(-3:3, 4, 7),
              big.(rand(0:1, 5, 5)), rand(Int8, 3, 3), [1//2 1//3; 1//5 1//7], rand(Bool, 4, 4),
              Complex.(rand(-2:2, 4, 4), 1), randn(Float32, 3, 5), rand(-big(2)^300:big(2)^300, 5, 5),
              [abs(i - j) <= 1 ? 1.0 : 0.0 for i in 1:30, j in 1:30], ones(Int, 18, 18),
              [i == j || (i <= 3 && j <= 3) ? 1 : 0 for i in 1:8, j in 1:8],
              [i == j ? 1.0 : (i < j && isodd(i + j) ? 2.0 : 0.0) for i in 1:12, j in 1:12],
              [1 1 0 0; 1 1 0 0; 1 1 0 0; 1 1 1 1],
              big.(rand(Xoshiro(1), -2^40:2^40, 20, 10))[:, repeat(1:10, inner = 2)])
        @test_opt target_modules = (MatrixPermanents,) permanent(A)
        @test_call permanent(A)
        @inferred permanent(A)
    end
    for A in (randn(6, 6), randn(ComplexF64, 6, 6), rand(0:1, 6, 6), [1//2 1//3; 1//5 1//7],
              Complex.(rand(-2:2, 4, 4), 1), randn(Float32, 3, 5), big.(randn(4, 4)),
              [i == j ? 1.0 : (i < j && isodd(i + j) ? 2.0 : 0.0) for i in 1:12, j in 1:12])
        @test_opt target_modules = (MatrixPermanents,) logpermanent(A)
        @test_call logpermanent(A)
        @inferred logpermanent(A)
    end
    for A in (randn(6, 6), randn(ComplexF64, 6, 6), rand(0:1, 6, 6), [1//2 1//3; 1//5 1//7],
              Complex.(rand(-2:2, 4, 4), 1), big.(rand(-9:9, 5, 5)), rand(-big(2)^90:big(2)^90, 4, 4),
              rand(Int8, 3, 3), big.(randn(4, 4)), [1 0 0; 0 0 0; 0 0 1],
              [i == j ? 1.0 : (i < j && isodd(i + j) ? 2.0 : 0.0) for i in 1:12, j in 1:12])
        @test_opt target_modules = (MatrixPermanents,) permanent_minors(A)
        @test_call permanent_minors(A)
        @inferred permanent_minors(A)
    end
    for A in (rand(6, 6), [1 2 0; 0 3 4; 0 0 5], [1 1 0; 1 1 0; 1 1 0], rand(0:1, 5, 5) .> 0,
              [1//2 1//3; 1//5 1//7], fill(big(10)^400, 3, 3), big.(rand(4, 4)),
              [i == j ? 1.0 : (abs(i - j) == 1 ? 0.5 : 0.0) for i in 1:12, j in 1:12])
        @test_opt target_modules = (MatrixPermanents,) permanent_bounds(A)
        @test_call permanent_bounds(A)
        @inferred permanent_bounds(A)
        @test_opt target_modules = (MatrixPermanents,) bethe_permanent(A)
        @test_call bethe_permanent(A)
        @inferred bethe_permanent(A)
        @test_opt target_modules = (MatrixPermanents,) MatrixPermanents.sinkhorn(A[:, :] .+ 1)
        @test_call MatrixPermanents.sinkhorn(A[:, :] .+ 1)
    end
    # permanent_estimate calls :exact and :auto through an inference barrier (a dynamic
    # call, so a first call of the samplers does not compile the exact pipelines): the
    # kernels behind it are checked here, the entry point for errors and its return type.
    MP = MatrixPermanents
    for A in ([i == j ? 1.0 : 0.05 for i in 1:8, j in 1:8], [i == j ? 1.0im : 0.05 + 0im for i in 1:8, j in 1:8])
        μ, π, B = MP._best_dominance(A)
        W = MP._walk_tables(B, π)
        @test_opt target_modules = (MatrixPermanents,) MP._walk_block(W, UInt64(1), 1, 100)
        @test_opt target_modules = (MatrixPermanents,) MP._walk_estimate(B, π, 100, UInt64(1), false)
        @test_opt target_modules = (MatrixPermanents,) MP._auto_estimate(A, 100, nothing, 0.99, UInt64(1), false, 1.25, 1e10, true, false)
        for m in (:gurvits, :walk, :exact, :auto)
            @test_call permanent_estimate(A; method = m, nsamples = 100, seed = 1)
            @inferred permanent_estimate(A; method = m, nsamples = 100, seed = 1)
        end
    end
    sym(X) = X + transpose(X)
    for A in (sym(randn(8, 8)), sym(rand(-3:3, 6, 6)), sym(randn(ComplexF64, 6, 6)))
        @test_opt target_modules = (MatrixPermanents,) hafnian(A)
        @test_opt target_modules = (MatrixPermanents,) loop_hafnian(A)
        @inferred hafnian(A)
        @inferred loop_hafnian(A)
    end
    @test_opt target_modules = (MatrixPermanents,) permanental_polynomial(rand(-2:2, 5, 5))
    @inferred permanental_polynomial(rand(-2:2, 5, 5))
    @test_call permanent_estimate(rand(5, 5); method = :bethe)
    @inferred permanent_estimate(rand(5, 5); method = :bethe)
    @test_call permanent_estimate(rand(5, 5); method = :sis, nsamples = 100, marginals = true)
    @inferred permanent_estimate(rand(5, 5); method = :sis, nsamples = 100, marginals = true)
    count_fixed(σ, l) = (count(i -> σ[i] == i, eachindex(σ)); nothing)
    @test_call sample_permutations(count_fixed, rand(5, 5); nsamples = 100)
    @inferred sample_permutations(count_fixed, rand(5, 5); nsamples = 100)
    g = MP._sis_graph(rand(Xoshiro(1), 8, 8))
    part = [MP._SamplePart(g, collect(1:8), collect(1:8), UInt64(1))]
    @test_opt target_modules = (MatrixPermanents,) MP._sample_permutations(
        count_fixed, part, zeros(Int, 8), 0.0, 0.0, 1.0, 100, UInt64(1), false)
    @test_opt target_modules = (MatrixPermanents,) MP._sis_block(g, UInt64(1), 1, 10, zeros(length(g.w)))
    @test_opt target_modules = (MatrixPermanents,) MP._sis_estimate(g, 100, UInt64(1), false, true)
    gb = MP._sis_graph([abs(i - j) <= 2 ? 1.0 + i / j : 0.0 for i in 1:20, j in 1:20]; bp = true)
    @test_opt target_modules = (MatrixPermanents,) MP._sis_block(gb, UInt64(1), 1, 10, zeros(length(gb.w)))
    @test_opt target_modules = (MatrixPermanents,) MP._sis_graph(rand(Xoshiro(1), 8, 8); bp = true)
    # Sparse input: the compressed-row walk and the sparse entry points.
    for A in (sparse([i == j ? 1.0 : (abs(i - j) == 1 ? 0.05 : 0.0) for i in 1:8, j in 1:8]),
              sparse([i == j ? 1.0im : (abs(i - j) == 1 ? 0.05 + 0im : 0.0im) for i in 1:8, j in 1:8]))
        B = MP._sparse_estimate_input(A)
        μ, π, Bd = MP._best_dominance(B)
        W = MP._walk_tables(Bd, π)
        @test_opt target_modules = (MatrixPermanents,) MP._walk_block(W, UInt64(1), 1, 100)
        @test_opt target_modules = (MatrixPermanents,) MP._walk_estimate(Bd, π, 100, UInt64(1), false)
        for m in (:walk, :auto)
            @test_call permanent_estimate(A; method = m, nsamples = 100, seed = 1)
            @inferred permanent_estimate(A; method = m, nsamples = 100, seed = 1)
        end
    end
    Sp = sparse([i == j ? 2.0 : (abs(i - j) == 1 ? 1.0 : 0.0) for i in 1:8, j in 1:8])
    @test_opt target_modules = (MatrixPermanents,) MP._nonnegative_support(Sp, "x")
    @test_call bethe_permanent(Sp)
    @test_call permanent_bounds(Sp)
    @test_call permanent_estimate(Sp; method = :sis, nsamples = 100, marginals = true)
    @inferred permanent_estimate(Sp; method = :sis, nsamples = 100, marginals = true)
end

@testset "Code quality (Aqua.jl)" begin
    Aqua.test_all(MatrixPermanents)
end

@testset "Code linting (JET.jl)" begin
    JET.test_package(MatrixPermanents; target_modules = (MatrixPermanents,))
end

end

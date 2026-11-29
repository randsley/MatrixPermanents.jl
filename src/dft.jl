# Fonollosa's discrete-Fourier formula for the permanent, evaluated in 𝔽_p and
# reconstructed by CRT. Independent of Ryser and Glynn, so it serves as an exact
# cross-check (`method = :dft`); it is never chosen by `:auto`.
#
# For an n×n matrix B and exponents a_0, …, a_{n-1}, the coefficient of x_0⋯x_{n-1} in
# Π_i Σ_j b_ij x_j is per(B). Substituting x_j = z^{a_j} and reading off one coefficient
# of the univariate polynomial by a length-N discrete Fourier transform gives
#
#     per(B) = (1/N) Σ_{r=0}^{N-1} ω^{-s r} Π_i Σ_j b_ij ω^{a_j r},   s = Σ_j a_j,
#
# for ω of exact order N, provided no other exponent vector k ≥ 0 with Σ k_j = n has
# Σ k_j a_j ≡ s (mod N) (Fonollosa 2026, Prop. 4). The identity holds in any field
# with a primitive N-th root of unity, in particular 𝔽_p with p ≡ 1 (mod N).
#
# Here a_j = 2^j and N = 2^n, so ω^{-s r} = ω^{r}. A multiset of n powers of two summing
# to 2^n − 1 or to 2^n − 1 + t·2^n must be the binary expansion of 2^n − 1 (it is the
# unique representation with the fewest terms, and n·2^{n-1} < 2^{n+1} − 1), so the
# condition holds. (The smallest valid N for this family, 2^n − 2^⌊log₂ n⌋ (Fonollosa
# 2026b), is not a power of two and would lose the bit structure used below.)
#
# Incremental evaluation. x_j(r) = ω^{2^j r} depends only on the bits r_0 … r_{n-1-j}
# of r. Flipping bit k of r multiplies x_j by ω^{±2^{j+k}} for j ≤ n−1−k and leaves the
# others unchanged. Points are visited in Gray-code order with Gray bit b driving bit
# k = n−1−b of r, so the most frequent flips touch the fewest coordinates: on average two
# coordinate changes per point, each a rank-one update y ← y + δ_j·B[:, j] of the row
# sums. With the m-fold product this is about 3m modular operations per point, over 2^n
# points: roughly 5× the work of Glynn's 2^{n-1} points at 2m operations each.
#
# Rectangular A (m < n): pad with n − m rows of ones, whose row sums are all
# s(r) = Σ_j x_j(r), and divide by (n − m)!.

# Primes p ≡ 1 (mod 2^max(n, 2)), 2^30 < p < 2^31, in decreasing order, until their
# product exceeds 2^(log2B + 1); padded to a multiple of 4 lanes when possible. Returns
# the primes and whether the product suffices. (p ≡ 1 mod 4 also for n = 1, so that
# Gaussian inputs have ι = √-1.)
function _dft_primes(n::Int, log2B::Float64)
    N = UInt64(1) << max(n, 2)
    ps = UInt32[]
    need = log2B + 1.0 + 1e-6
    acc = 0.0
    t = (UInt64(2)^31 - 2) ÷ N
    while t >= 1
        p = t * N + 1
        p < UInt64(2)^30 && break
        if _isprime_u32(p)
            push!(ps, UInt32(p))
            acc += log2(Float64(p))
            acc > need && length(ps) % 4 == 0 && return ps, true
        end
        t -= 1
    end
    return ps, acc > need
end

# An element of exact order 2^n in 𝔽_p (p ≡ 1 mod 2^n): h = g^((p-1)/2^n) for a
# quadratic non-residue g, since then h^(2^(n-1)) = g^((p-1)/2) = −1.
function _root_of_unity(p::UInt32, n::Int)
    P = UInt64(p)
    for g in UInt64(2):UInt64(1000)
        _powmod_u64(g, (P - 1) ÷ 2, P) == P - 1 && return _powmod_u64(g, (P - 1) >> n, P)
    end
    error("no quadratic non-residue found modulo $p")
end

@inline function _mont_pow(x::UInt32, e::Int, one_m::UInt32, p::UInt32, q::UInt32)
    r = one_m
    while e > 0
        isodd(e) && (r = _mulm(r, x, p, q))
        x = _mulm(x, x, p, q)
        e >>= 1
    end
    return r
end

"""
    _dft_block_sum(Bm, W, Winv, one_m, L, n, lo, hi) -> Vector{UInt32}

Lane-wise sum of `ω^r · Π_i y_i(r) · s(r)^(n-m)` over the evaluation points `r(k)`,
`lo ≤ k < hi`, in Montgomery form. `W[k, t+1] = ω^(2^t)` and `Winv[k, t+1] = ω^(-2^t)`
in lane `k`.
"""
function _dft_block_sum(Bm::Array{UInt32, 3}, W::Matrix{UInt32}, Winv::Matrix{UInt32},
                        one_m::Vector{UInt32}, L::ModLanes, n::Int, lo::Int, hi::Int)
    K, m, _ = size(Bm)
    P = L.p; Q = L.q
    pad = n - m
    # Point r of Gray index k: Gray bit b is bit n-1-b of r.
    g = lo ⊻ (lo >> 1)
    r = 0
    for b in 0:(n - 1)
        (g >> b) & 1 == 1 && (r |= 1 << (n - 1 - b))
    end
    x = Matrix{UInt32}(undef, K, n)        # x[k, j+1] = ω^(2^j r)
    y = zeros(UInt32, K, m)                # row sums Σ_j b_ij x_j
    s = zeros(UInt32, K)                   # Σ_j x_j (padding rows)
    wr = Vector{UInt32}(undef, K)          # ω^r
    δ = Vector{UInt32}(undef, K)
    prod = Vector{UInt32}(undef, K)
    acc = zeros(UInt32, K)
    @inbounds for k in 1:K
        # ω^(2^j r) = Π_{t : bit t of r} ω^(2^(j+t)), with ω^(2^u) = 1 for u ≥ n.
        for j in 0:(n - 1)
            v = one_m[k]
            for t in 0:(n - 1 - j)
                (r >> t) & 1 == 1 && (v = _mulm(v, W[k, j + t + 1], P[k], Q[k]))
            end
            x[k, j + 1] = v
            s[k] = _addm(s[k], v, P[k])
            for i in 1:m
                y[k, i] = _addm(y[k, i], _mulm(Bm[k, i, j + 1], v, P[k], Q[k]), P[k])
            end
        end
        v = one_m[k]
        for t in 0:(n - 1)
            (r >> t) & 1 == 1 && (v = _mulm(v, W[k, t + 1], P[k], Q[k]))
        end
        wr[k] = v
    end
    for idx in lo:(hi - 1)
        if idx > lo
            b = trailing_zeros(idx)
            g ⊻= 1 << b
            kb = n - 1 - b                 # bit of r that flips
            up = (g >> b) & 1 == 1         # r gains 2^kb
            T = up ? W : Winv
            @inbounds for j in 0:b         # coordinates x_0 … x_b change
                @simd for k in 1:K
                    old = x[k, j + 1]
                    new = _mulm(old, T[k, j + kb + 1], P[k], Q[k])
                    x[k, j + 1] = new
                    δ[k] = _subm(new, old, P[k])
                    s[k] = _addm(s[k], δ[k], P[k])
                end
                for i in 1:m
                    @simd for k in 1:K
                        y[k, i] = _addm(y[k, i], _mulm(Bm[k, i, j + 1], δ[k], P[k], Q[k]), P[k])
                    end
                end
            end
            @inbounds @simd for k in 1:K
                wr[k] = _mulm(wr[k], T[k, kb + 1], P[k], Q[k])
            end
        end
        @inbounds @simd for k in 1:K
            prod[k] = wr[k]
        end
        @inbounds for i in 1:m
            @simd for k in 1:K
                prod[k] = _mulm(prod[k], y[k, i], P[k], Q[k])
            end
        end
        if pad > 0
            @inbounds for k in 1:K
                prod[k] = _mulm(prod[k], _mont_pow(s[k], pad, one_m[k], P[k], Q[k]), P[k], Q[k])
            end
        end
        @inbounds @simd for k in 1:K
            acc[k] = _addm(acc[k], prod[k], P[k])
        end
    end
    return acc
end

"""
    _run_dft(A, threads) -> BigInt or Complex{BigInt}

Exact permanent of an integer or Gaussian-integer m×n matrix (m ≤ n) by the DFT
formula over 2^n points, in 𝔽_p for primes p ≡ 1 (mod 2^n), then CRT.
"""
function _run_dft(A::Matrix{T}, lB::Float64, threads::Bool) where {T}
    m, n = size(A)
    gaussian = T <: Complex
    ps, enough = _dft_primes(n, lB)
    if !enough
        throw(ArgumentError("method = :dft needs primes p ≡ 1 (mod 2^$n) in (2^30, 2^31) " *
                            "whose product exceeds twice the bound 2^$(round(lB; digits = 1)) " *
                            "on |per(A)|, but there are only $(length(ps)); use method = :glynn"))
    end
    L = _mod_lanes(ps, gaussian)
    NL = length(L)
    Bm = Array{UInt32, 3}(undef, NL, m, n)
    W = Matrix{UInt32}(undef, NL, n)
    Winv = Matrix{UInt32}(undef, NL, n)
    one_m = Vector{UInt32}(undef, NL)
    for k in 1:NL
        p = L.p[k]
        P = Int64(p)
        ω = Int64(_root_of_unity(p, n))
        ωinv = invmod(ω, P)
        one_m[k] = _to_mont(Int64(1), p)
        for t in 0:(n - 1)
            W[k, t + 1] = _to_mont(powermod(ω, big(2)^t, P), p)
            Winv[k, t + 1] = _to_mont(powermod(ωinv, big(2)^t, P), p)
        end
        for i in 1:m, j in 1:n
            Bm[k, i, j] = _to_mont(_residue(A[i, j], L, k), p)
        end
    end
    nb = _nblocks(n)
    len = (1 << n) ÷ nb
    partial = Vector{Vector{UInt32}}(undef, nb)
    ntasks = threads ? min(Threads.nthreads(), nb) : 1
    block(b) = _dft_block_sum(Bm, W, Winv, one_m, L, n, (b - 1) * len, b * len)
    if ntasks == 1
        for b in 1:nb
            partial[b] = block(b)
        end
    else
        tasks = Vector{Task}(undef, ntasks)
        for t in 1:ntasks
            tasks[t] = Threads.@spawn for b in t:ntasks:nb
                partial[b] = block(b)
            end
        end
        foreach(wait, tasks)
    end
    r = Vector{Int64}(undef, NL)
    norm = big(2)^n * factorial(big(n - m))
    for k in 1:NL
        p = L.p[k]
        P = Int64(p)
        S = partial[1][k]
        for b in 2:nb
            S = _addm(S, partial[b][k], p)
        end
        r[k] = _mulmod64(_from_mont(S, p, L.q[k]), invmod(Int64(mod(norm, P)), P), P)
    end
    return _mod_combine(r, L, T)
end

# Multi-modular exact arithmetic: the Gray-code series modulo many word-size primes,
# followed by Chinese remaindering.
#
# Every formula of `formulas.jl` is a polynomial identity over ℤ, apart from its final
# division by 2^(n-1)·(n-m)! (Glynn), which is invertible modulo any prime p > n. So for
# a prime p the residue per(A) mod p is obtained by running the same series in 𝔽_p and
# multiplying by the modular inverse of the normalisation. With primes p_1, …, p_K
# whose product M exceeds 2B, for an a priori bound |per(A)| ≤ B, the residues determine
# per(A) uniquely in the symmetric range (-M/2, M/2) (Chinese remainder theorem).
#
# Arithmetic: primes p ≡ 1 (mod 4) with 2^30 < p < 2^31, in Montgomery form with R = 2^32.
# The lanes (one per prime) are the innermost, contiguous dimension of every array, so
# each step of the series is a short loop of independent 32-bit operations. LLVM
# vectorises it (on AArch64 NEON: umull/mul/umlal/ushr/umin, four lanes per register).
# This replaces the O(m²) limb operations per term of the GMP kernel by O(m·K) lane
# operations, with K ≈ log₂(B)/31.
#
# Gaussian integers use two lanes per prime, for the two embeddings i ↦ ±ι of ℤ[i] into
# 𝔽_p, where ι² ≡ -1 exists because p ≡ 1 (mod 4). From P₊ = re + ι·im and
# P₋ = re - ι·im, re = (P₊ + P₋)/2 and im = (P₊ - P₋)/(2ι).

# ------------------------------------------------------------------ primes

# Deterministic Miller–Rabin for n < 2^32: the bases 2, 7 and 61 suffice
# (Jaeschke 1993). All intermediate products are < 2^64.
function _powmod_u64(a::UInt64, e::UInt64, n::UInt64)
    r = UInt64(1)
    a %= n
    while e != 0
        isodd(e) && (r = r * a % n)
        a = a * a % n
        e >>= 1
    end
    return r
end

function _isprime_u32(n::UInt64)
    n < 2 && return false
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61)
        n % q == 0 && return n == q
    end
    d = n - 1
    s = trailing_zeros(d)
    d >>= s
    for a in (UInt64(2), UInt64(7), UInt64(61))
        x = _powmod_u64(a, d, n)
        (x == 1 || x == n - 1) && continue
        witness = true
        for _ in 1:(s - 1)
            x = x * x % n
            if x == n - 1
                witness = false
                break
            end
        end
        witness && return false
    end
    return true
end

# The largest `count` primes p ≡ 1 (mod 4) below 2^31, in decreasing order. Their
# product exceeds 2^(30.99·count); 4096 of them cover |per(A)| < 2^126900.
function _make_primes(count::Int)
    ps = UInt32[]
    n = UInt64(2)^31 - 3                      # ≡ 1 (mod 4)
    while length(ps) < count
        _isprime_u32(n) && push!(ps, UInt32(n))
        n -= 4
    end
    return ps
end

const MOD_PRIMES = _make_primes(4096)

# ------------------------------------------------------------ Montgomery arithmetic

# -p⁻¹ mod 2^32 by Newton–Hensel iteration (p odd).
function _neg_inv32(p::UInt32)
    x = p                                      # correct to 3 bits
    for _ in 1:4
        x *= 0x00000002 - p * x                # 6, 12, 24, 48 bits
    end
    return -x
end

# Montgomery reduction of t < p·2^32: returns t·2^-32 mod p in [0, p). With p < 2^31,
# t + m·p < 2^64 and u < 2p < 2^32, so one unsigned min gives the canonical residue.
@inline function _redc(t::UInt64, p::UInt32, q::UInt32)
    mq = (t % UInt32) * q
    u = ((t + widemul(mq, p)) >> 32) % UInt32
    return min(u, u - p)
end
@inline _mulm(a::UInt32, b::UInt32, p::UInt32, q::UInt32) = _redc(widemul(a, b), p, q)
# a ± b mod p for a, b < p < 2^31: the wrapped wrong candidate is always the larger one.
@inline _addm(a::UInt32, b::UInt32, p::UInt32) = (s = a + b; min(s, s - p))
@inline _subm(a::UInt32, b::UInt32, p::UInt32) = (d = a - b; min(d, d + p))

"""
    ModLanes

Moduli of the multi-modular kernel: lane `k` computes in 𝔽_{p[k]} (Montgomery form,
`q[k] = -p[k]⁻¹ mod 2^32`). `iota[k]` is the image of the imaginary unit in that lane
(zero for real inputs).
"""
struct ModLanes
    p::Vector{UInt32}
    q::Vector{UInt32}
    iota::Vector{Int64}
end

Base.length(L::ModLanes) = length(L.p)

# Square root of -1 modulo p ≡ 1 (mod 4): g^((p-1)/4) for any quadratic non-residue g.
function _sqrt_minus_one(p::UInt32)
    P = UInt64(p)
    for g in UInt64(2):UInt64(1000)
        _powmod_u64(g, (P - 1) ÷ 2, P) == P - 1 && return Int64(_powmod_u64(g, (P - 1) ÷ 4, P))
    end
    error("no quadratic non-residue found modulo $p")   # unreachable for primes
end

# Lanes for the primes `ps`: one lane per prime for real inputs, two (i ↦ ±ι) for
# Gaussian inputs.
_mod_lanes(K::Int, gaussian::Bool) = _mod_lanes(MOD_PRIMES[1:K], gaussian)

function _mod_lanes(ps::Vector{UInt32}, gaussian::Bool)
    K = length(ps)
    if !gaussian
        return ModLanes(ps, _neg_inv32.(ps), zeros(Int64, K))
    end
    p2 = repeat(ps; inner = 2)
    iota = Vector{Int64}(undef, 2K)
    for t in 1:K
        s = _sqrt_minus_one(ps[t])
        iota[2t - 1] = s
        iota[2t] = Int64(ps[t]) - s
    end
    return ModLanes(p2, _neg_inv32.(p2), iota)
end

# Number of primes whose product exceeds 2^(log2B + 1), i.e. M > 2B, rounded up to a
# multiple of `multiple` (4 for the CPU kernel, so that the lane loops have no scalar
# remainder: one NEON/SSE register holds four lanes; surplus primes only add
# redundancy). Returns `nothing` when the prime table is too short (the GMP kernel is
# used instead).
function _mod_prime_count(log2B::Float64, multiple::Int = 4)
    need = log2B + 1.0 + 1e-6
    acc = 0.0
    for (k, p) in enumerate(MOD_PRIMES)
        acc += log2(Float64(p))
        acc > need && return min(cld(k, multiple) * multiple, length(MOD_PRIMES))
    end
    return nothing
end

# Residue of an integer in lane k, as a plain value in [0, p).
_residue(x::Integer, L::ModLanes, k::Int) = Int64(mod(x, Int64(L.p[k])))
function _residue(z::Complex{<:Integer}, L::ModLanes, k::Int)
    p = Int64(L.p[k])
    return mod(_residue(real(z), L, k) + _residue(imag(z), L, k) * L.iota[k], p)
end

# Plain residue r ∈ [0, p) → Montgomery form r·2^32 mod p.
_to_mont(r::Int64, p::UInt32) = UInt32((UInt128(r) << 32) % p)
_from_mont(x::UInt32, p::UInt32, q::UInt32) = Int64(_redc(UInt64(x), p, q))

# ----------------------------------------------------------------- the kernel

"""
    ModTable(w, skip)

Popcount weights in Montgomery form, `w[k, c+1]` for lane `k`, with `skip[c+1]` set
when the exact integer weight is zero.
"""
struct ModTable
    w::Matrix{UInt32}
    skip::Vector{Bool}
end

@inline _mod_needs(::AlternatingWeights, c::Int) = true
@inline _mod_needs(w::ModTable, c::Int) = !@inbounds(w.skip[c + 1])

@inline function _mod_accumulate!(acc::Vector{UInt32}, ::AlternatingWeights, c::Int,
                                  pa::Vector{UInt32}, L::ModLanes)
    P = L.p
    if isodd(c)
        @inbounds @simd for k in eachindex(acc)
            acc[k] = _subm(acc[k], pa[k], P[k])
        end
    else
        @inbounds @simd for k in eachindex(acc)
            acc[k] = _addm(acc[k], pa[k], P[k])
        end
    end
    return acc
end

@inline function _mod_accumulate!(acc::Vector{UInt32}, w::ModTable, c::Int,
                                  pa::Vector{UInt32}, L::ModLanes)
    P = L.p; Q = L.q; W = w.w
    @inbounds @simd for k in eachindex(acc)
        acc[k] = _addm(acc[k], _mulm(W[k, c + 1], pa[k], P[k], Q[k]), P[k])
    end
    return acc
end

# v[:, i] = op(v[:, i], D[:, i, j]) for all rows i, lane-wise.
@inline function _mod_update!(op::F, v::Matrix{UInt32}, D::Array{UInt32, 3}, j::Int,
                              L::ModLanes) where {F}
    K, m = size(v)
    P = L.p
    @inbounds for i in 1:m
        @simd for k in 1:K
            v[k, i] = op(v[k, i], D[k, i, j], P[k])
        end
    end
    return v
end

# The update fused with the lane-wise product Π_i v[k, i] → pa[k]. Two partial
# products (odd and even rows) halve the length of the dependent multiply chain.
@inline function _mod_update_product!(op::F, v::Matrix{UInt32}, D::Array{UInt32, 3}, j::Int,
                                      pa::Vector{UInt32}, pb::Vector{UInt32},
                                      L::ModLanes) where {F}
    K, m = size(v)
    P = L.p; Q = L.q
    @inbounds @simd for k in 1:K
        x = op(v[k, 1], D[k, 1, j], P[k]); v[k, 1] = x
        pa[k] = x
    end
    m == 1 && return pa
    @inbounds @simd for k in 1:K
        x = op(v[k, 2], D[k, 2, j], P[k]); v[k, 2] = x
        pb[k] = x
    end
    i = 3
    @inbounds while i + 1 <= m
        @simd for k in 1:K
            x = op(v[k, i], D[k, i, j], P[k]); v[k, i] = x
            y = op(v[k, i + 1], D[k, i + 1, j], P[k]); v[k, i + 1] = y
            pa[k] = _mulm(pa[k], x, P[k], Q[k])
            pb[k] = _mulm(pb[k], y, P[k], Q[k])
        end
        i += 2
    end
    if i == m
        @inbounds @simd for k in 1:K
            x = op(v[k, m], D[k, m, j], P[k]); v[k, m] = x
            pa[k] = _mulm(pa[k], x, P[k], Q[k])
        end
    end
    @inbounds @simd for k in 1:K
        pa[k] = _mulm(pa[k], pb[k], P[k], Q[k])
    end
    return pa
end

# Product without update (block start).
function _mod_product!(v::Matrix{UInt32}, pa::Vector{UInt32}, L::ModLanes)
    K, m = size(v)
    P = L.p; Q = L.q
    @inbounds for k in 1:K
        pa[k] = v[k, 1]
    end
    @inbounds for i in 2:m
        @simd for k in 1:K
            pa[k] = _mulm(pa[k], v[k, i], P[k], Q[k])
        end
    end
    return pa
end

"""
    _mod_block_sum(D, v0, w, L, lo, hi) -> Vector{UInt32}

Lane-wise residues (Montgomery form) of the Gray-code series over `lo ≤ k < hi`; the
modular counterpart of [`_gray_block_sum`](@ref).
"""
function _mod_block_sum(D::Array{UInt32, 3}, v0::Matrix{UInt32}, w, L::ModLanes, lo::Int, hi::Int)
    K = size(v0, 1)
    v = copy(v0)
    pa = Vector{UInt32}(undef, K)
    pb = Vector{UInt32}(undef, K)
    acc = zeros(UInt32, K)
    g = lo ⊻ (lo >> 1)
    x = g
    while x != 0
        _mod_update!(_addm, v, D, trailing_zeros(x) + 1, L)
        x &= x - 1
    end
    c = count_ones(g)
    if _mod_needs(w, c)
        _mod_accumulate!(acc, w, c, _mod_product!(v, pa, L), L)
    end
    for k in (lo + 1):(hi - 1)
        b = trailing_zeros(k)
        g ⊻= 1 << b
        if (g >> b) & 1 == 1
            c += 1
            if _mod_needs(w, c)
                _mod_accumulate!(acc, w, c, _mod_update_product!(_addm, v, D, b + 1, pa, pb, L), L)
            else
                _mod_update!(_addm, v, D, b + 1, L)
            end
        else
            c -= 1
            if _mod_needs(w, c)
                _mod_accumulate!(acc, w, c, _mod_update_product!(_subm, v, D, b + 1, pa, pb, L), L)
            else
                _mod_update!(_subm, v, D, b + 1, L)
            end
        end
    end
    return acc
end

# Full series, blocked and threaded exactly like `_gray_sum`. Block results are exact
# residues, so the reduction order does not matter; it is kept fixed anyway.
function _mod_sum(D::Array{UInt32, 3}, v0::Matrix{UInt32}, w, L::ModLanes, nbits::Int, threads::Bool)
    nb = _nblocks(nbits)
    len = (1 << nbits) ÷ nb
    partial = Vector{Vector{UInt32}}(undef, nb)
    ntasks = threads ? min(Threads.nthreads(), nb) : 1
    if ntasks == 1
        for b in 1:nb
            partial[b] = _mod_block_sum(D, v0, w, L, (b - 1) * len, b * len)
        end
    else
        tasks = Vector{Task}(undef, ntasks)
        for t in 1:ntasks
            tasks[t] = Threads.@spawn for b in t:ntasks:nb
                partial[b] = _mod_block_sum(D, v0, w, L, (b - 1) * len, b * len)
            end
        end
        foreach(wait, tasks)
    end
    s = partial[1]
    for b in 2:nb, k in eachindex(s)
        s[k] = _addm(s[k], partial[b][k], L.p[k])
    end
    return s
end

# ------------------------------------------------------------ reconstruction

# Garner's mixed-radix Chinese remaindering, mapped to the symmetric range (-M/2, M/2].
function _crt(r::AbstractVector{Int64}, p::AbstractVector{Int64})
    x = BigInt(r[1])
    M = BigInt(p[1])
    for k in 2:length(r)
        pk = p[k]
        xm = Int64(mod(x, pk))
        Mm = Int64(mod(M, pk))
        t = mod(widemul(r[k] - xm + pk, invmod(Mm, pk)), pk) % Int64
        Base.GMP.MPZ.add!(x, M * t)
        Base.GMP.MPZ.mul_si!(M, pk)
    end
    return x > (M >> 1) ? x - M : x
end

_mulmod64(a::Int64, b::Int64, p::Int64) = mod(widemul(a, b), p) % Int64

"""
    _run_modular(A, alg, K, threads) -> BigInt or Complex{BigInt}

Exact permanent of an integer or Gaussian-integer matrix by `alg ∈ (:ryser, :glynn)`
modulo the first `K` primes of `MOD_PRIMES` (product > 2·bound), then CRT.
"""
function _run_modular(A::Matrix{T}, alg::Symbol, K::Int, threads::Bool) where {T}
    Dm, v0m, wm, L, nbits = _mod_setup(A, alg, K)
    return _mod_finish(_mod_sum(Dm, v0m, wm, L, nbits, threads), alg, size(A)..., L, T)
end

"""
    _mod_setup(A, alg, K) -> (D, v0, w, L, nbits)

The Gray-code series of `alg` for `A`, reduced into the Montgomery residues of the first
`K` primes (two lanes per prime for Gaussian integers): `D[k, i, j]`, `v0[k, i]`, the
weights (`AlternatingWeights` or a [`ModTable`](@ref)), the lanes and the series length.
Shared by the CPU kernel and the GPU extension.
"""
function _mod_setup(A::Matrix{T}, alg::Symbol, K::Int) where {T}
    m, n = size(A)
    gaussian = T <: Complex
    Ab = gaussian ? Matrix{Complex{BigInt}}(A) : Matrix{BigInt}(A)
    D, v0, w, nbits = alg === :glynn ? _glynn_parts(Ab) : _ryser_parts(Ab)
    L = _mod_lanes(K, gaussian)
    NL = length(L)
    nd = size(D, 2)
    Dm = Array{UInt32, 3}(undef, NL, m, nd)
    v0m = Matrix{UInt32}(undef, NL, m)
    for k in 1:NL
        p = L.p[k]
        for i in 1:m
            v0m[k, i] = _to_mont(_residue(v0[i], L, k), p)
            for j in 1:nd
                Dm[k, i, j] = _to_mont(_residue(D[i, j], L, k), p)
            end
        end
    end
    wm = if w isa TableWeights
        W = Matrix{UInt32}(undef, NL, length(w.table))
        for k in 1:NL, c in eachindex(w.table)
            W[k, c] = _to_mont(_residue(w.table[c], L, k), L.p[k])
        end
        ModTable(W, iszero.(w.table))
    else
        w
    end
    return Dm, v0m, wm, L, nbits
end

"""
    _mod_finish(S, alg, m, n, L, T) -> BigInt or Complex{BigInt}

Normalise the lane sums `S` (Montgomery form) of the series of `alg` for an m×n matrix:
Glynn divides by 2^(n-1)·(n-m)!, square Ryser carries (-1)^n. Then CRT.
"""
function _mod_finish(S::Vector{UInt32}, alg::Symbol, m::Int, n::Int, L::ModLanes, ::Type{T}) where {T}
    NL = length(L)
    norm = alg === :glynn ? big(2)^(n - 1) * factorial(big(n - m)) : big(1)
    sgn = (alg === :ryser && m == n && isodd(n)) ? -1 : 1
    r = Vector{Int64}(undef, NL)
    for k in 1:NL
        p = Int64(L.p[k])
        f = invmod(Int64(mod(norm, p)), p)
        sgn < 0 && (f = p - f)
        r[k] = _mulmod64(_from_mont(S[k], L.p[k], L.q[k]), f, p)
    end
    return _mod_combine(r, L, T)
end

# --------------------------------------------------------------- accelerators
#
# `permanent(A; backend)` runs the series on a KernelAbstractions backend (Metal, CUDA,
# ROCm, oneAPI, or KernelAbstractions.CPU()). The kernel lives in the package extension
# `MatrixPermanentsKernelAbstractionsExt`, which adds a method to `_mod_sum_backend`.

"""
    _mod_sum_backend(backend, D, v0, w, L, nbits) -> Vector{UInt32}

Lane sums of the modular Gray-code series computed on `backend`. Implemented by the
KernelAbstractions extension; this fallback explains how to load it.
"""
function _mod_sum_backend(backend, D, v0, w, L, nbits)
    throw(ArgumentError("backend = $(repr(backend)) needs the KernelAbstractions extension: " *
                        "load KernelAbstractions.jl and a GPU package first (e.g. `using Metal` " *
                        "and pass `backend = MetalBackend()`)"))
end

# Exact permanent on an accelerator: the multi-modular series with the minimal number of
# primes (no padding), summed by `_mod_sum_backend`, normalised and recombined on the CPU.
function _run_backend(backend, A::Matrix{T}, alg::Symbol, lB::Float64) where {T}
    K = _mod_prime_count(lB, 1)
    K === nothing && throw(ArgumentError("the permanent bound 2^$(round(Int, lB)) exceeds the " *
                                         "prime table of the accelerator kernel; use the CPU"))
    _, n = size(A)
    nbits = alg === :glynn ? n - 1 : n
    nbits > MAX_GRAY_BITS && throw(ArgumentError("matrix too large for method = :$alg"))
    Dm, v0m, wm, L, nbits = _mod_setup(A, alg, K)
    return _mod_finish(_mod_sum_backend(backend, Dm, v0m, wm, L, nbits), alg, size(A)..., L, T)
end

# CRT of lane residues r, dispatched on the element type T of the input so that the
# result type is inferable. For Gaussian inputs, lanes 2t-1 and 2t hold the images under
# i ↦ ±ι modulo the same prime, from which the real and imaginary parts are separated.
_mod_combine(r::Vector{Int64}, L::ModLanes, ::Type{<:Integer}) = _crt(r, Int64.(L.p))

function _mod_combine(r::Vector{Int64}, L::ModLanes, ::Type{<:Complex})
    K = length(r) ÷ 2
    re = Vector{Int64}(undef, K)
    im = Vector{Int64}(undef, K)
    ps = Vector{Int64}(undef, K)
    for t in 1:K
        p = Int64(L.p[2t])
        ι = L.iota[2t - 1]
        Pp, Pm = r[2t - 1], r[2t]
        re[t] = _mulmod64(mod(Pp + Pm, p), invmod(2, p), p)
        im[t] = _mulmod64(mod(Pp - Pm, p), invmod(_mulmod64(2, ι, p), p), p)
        ps[t] = p
    end
    return complex(_crt(re, ps), _crt(im, ps))
end

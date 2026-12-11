# Randomised estimate of the permanent (Gurvits' estimator; Glynn's formula sampled).
#
# For x uniform on {±1}ⁿ, X = Π_i x_i · Π_j (A x)_j has E[X] = per(A) and
# |X| ≤ ‖A‖₂ⁿ. `permanent_estimate` averages independent samples of X. It reports
# the sample standard error and a Hoeffding half-width, both of which hold without any
# assumption on A beyond squareness. See dev/notes/glynn-estimator.md.
#
# The package has no dependencies, so the generator (xoshiro256++, seeded by
# splitmix64) and the matrix-vector products are written out here. A side effect is that
# the random stream depends only on the seed, not on the Julia version.

# ------------------------------------------------------------------ generator

# splitmix64: returns (new state, output).
@inline function _splitmix64(x::UInt64)
    x += 0x9e3779b97f4a7c15
    z = x
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return x, z ⊻ (z >> 31)
end

# xoshiro256++ (Blackman and Vigna): returns (output, new state).
@inline function _xoshiro_next(s::NTuple{4, UInt64})
    s0, s1, s2, s3 = s
    result = bitrotate(s0 + s3, 23) + s0
    t = s1 << 17
    s2 ⊻= s0
    s3 ⊻= s1
    s1 ⊻= s2
    s0 ⊻= s3
    s2 ⊻= t
    s3 = bitrotate(s3, 45)
    return result, (s0, s1, s2, s3)
end

# The state of stream `b` for `seed`: four splitmix64 outputs from a start that mixes
# the seed and the stream number. Streams of one seed are independent in practice.
function _xoshiro_stream(seed::UInt64, b::Integer)
    x = seed ⊻ (UInt64(b) * 0xd1342543de82ef95)
    x, s0 = _splitmix64(x)
    x, s1 = _splitmix64(x)
    x, s2 = _splitmix64(x)
    x, s3 = _splitmix64(x)
    return (s0, s1, s2, s3)
end

# ------------------------------------------------------------------ bounds

# A rigorous upper bound on log ‖B‖₂. With M = BᴴB, λ_max(M) ≤ (tr M^p)^{1/p} for
# p = 2^Q, an overestimate by at most a factor n^{1/p}. M^p is formed by repeated
# squaring, renormalised by its trace at each step; tr(P²) = Σ|P_ij|² for Hermitian P,
# which has no cancellation. Q is chosen so that ‖B‖₂ⁿ is overestimated by at most a
# factor of about 2 (n^{n/(2p)} ≤ 2), capped to bound the O(n³ Q) cost. The final
# factor 1 + 1e-6 covers rounding.
function _log_opnorm_bound(B::Matrix{T}) where {T}
    n = size(B, 1)
    n == 0 && return -Inf
    M = Matrix{T}(undef, n, n)
    _gram!(M, B)
    t = sum(i -> real(M[i, i]), 1:n)
    t > 0 || return -Inf
    M ./= t
    s = log(t)                       # M_true^(2^k) = exp(s) · M
    Q = n == 1 ? 0 : clamp(ceil(Int, log2(n * log2(n) / 2)), 1, ESTIMATE_NORM_SQUARINGS)
    P = similar(M)
    for _ in 1:Q
        _square_hermitian!(P, M)
        c = sum(i -> real(P[i, i]), 1:n)
        c > 0 || return -Inf
        P ./= c
        s = 2s + log(c)
        M, P = P, M
    end
    # tr(M) = 1 now, so λ_max(BᴴB) ≤ exp(s / 2^Q).
    return s / (2 * exp2(Q)) + log1p(1e-6)
end

# M = BᴴB.
function _gram!(M::Matrix{T}, B::Matrix{T}) where {T}
    n = size(B, 1)
    @inbounds for j in 1:n, i in 1:n
        acc = zero(T)
        @simd for k in 1:n
            acc += conj(B[k, i]) * B[k, j]
        end
        M[i, j] = acc
    end
    return M
end

# P = M², M Hermitian (so (M²)_ij = Σ_k conj(M_ki) M_kj, column access only).
_square_hermitian!(P::Matrix, M::Matrix) = _gram!(P, M)

# log Π_j ‖row_j‖₁: |(Bx)_j| ≤ ‖row_j‖₁ for x ∈ {±1}ⁿ, so |X| ≤ Π_j ‖row_j‖₁.
function _log_rowsum_bound(B::Matrix)
    s = 0.0
    for j in axes(B, 1)
        r = sum(abs, view(B, j, :))
        s += log(r)
    end
    return s
end

# ------------------------------------------------------------------ sampling

# Samples are processed ESTIMATE_GROUP at a time, so that each column of B, once loaded,
# updates several row-sum vectors.
const ESTIMATE_GROUP = 8

"""
    _estimate_block(B, seed, b, len) -> (S, S2)

Sum of `len` samples of X = Π_i x_i Π_j (Bx)_j and of |X|², with signs from stream `b`
of `seed`. `x_1 = +1` throughout: X is even in x, so this leaves its distribution
unchanged. The products use four partial products in a fixed order, so the result
depends only on `(B, seed, b, len)`.
"""
function _estimate_block(B::Matrix{T}, seed::UInt64, b::Int, len::Int) where {T}
    n = size(B, 1)
    G = ESTIMATE_GROUP
    st = _xoshiro_stream(seed, b)
    Y = Matrix{T}(undef, n, G)
    words = Matrix{UInt64}(undef, cld(n - 1, 64), G)
    r = (n - 1) % 64
    lastmask = r == 0 ? typemax(UInt64) : (UInt64(1) << r) - 1
    S = zero(T)
    S2 = 0.0
    done = 0
    @inbounds while done < len
        g = min(G, len - done)
        for k in 1:g, w in axes(words, 1)
            words[w, k], st = _xoshiro_next(st)
        end
        for k in 1:g                   # only the n - 1 bits used as signs count
            words[end, k] &= lastmask
        end
        for k in 1:g, j in 1:n
            Y[j, k] = B[j, 1]
        end
        for i in 2:n
            w, bit = divrem(i - 2, 64)
            for k in 1:g
                if (words[w + 1, k] >> bit) & 1 == 0
                    @simd for j in 1:n
                        Y[j, k] += B[j, i]
                    end
                else
                    @simd for j in 1:n
                        Y[j, k] -= B[j, i]
                    end
                end
            end
        end
        for k in 1:g
            p1 = p2 = p3 = p4 = one(T)
            j = 1
            while j + 3 <= n
                p1 *= Y[j, k]
                p2 *= Y[j + 1, k]
                p3 *= Y[j + 2, k]
                p4 *= Y[j + 3, k]
                j += 4
            end
            while j <= n
                p1 *= Y[j, k]
                j += 1
            end
            v = (p1 * p2) * (p3 * p4)
            neg = 0
            for w in axes(words, 1)
                neg += count_ones(words[w, k])
            end
            isodd(neg) && (v = -v)
            S += v
            S2 += abs2(v)
        end
        done += g
    end
    return S, S2
end

# ------------------------------------------------------------------ driver

_estimate_type(::Type{<:Real}) = Float64
_estimate_type(::Type{<:Complex}) = ComplexF64

function _estimate_input(A::AbstractMatrix)
    T = eltype(A)
    if T <: Union{BigFloat, Complex{BigFloat}}
        throw(ArgumentError("permanent_estimate samples in Float64; a BigFloat matrix " *
                            "would lose its precision. Use permanent for an exact or " *
                            "full-precision value"))
    end
    if !(T <: Union{Real, Complex})
        throw(ArgumentError("permanent_estimate needs real or complex entries; element " *
                            "type $T is not supported"))
    end
    m, n = size(A)
    m == n || throw(ArgumentError("permanent_estimate needs a square matrix; got $m×$n " *
                                  "(rectangular matrices are not supported yet)"))
    F = _estimate_type(T)
    B = Matrix{F}(undef, n, n)
    for j in 1:n, i in 1:n
        x = convert(F, A[i, j])
        isfinite(x) || throw(ArgumentError("permanent_estimate needs finite entries; " *
                                           "A[$i, $j] = $(A[i, j])"))
        B[i, j] = x
    end
    return B
end

# Scale each row by a power of two (exact) so that its 2-norm lies in [1, 2); returns
# the total exponent, or nothing if a row is zero.
function _estimate_scale!(B::Matrix)
    E = 0
    for j in axes(B, 1)
        r = sqrt(sum(abs2, view(B, j, :)))
        iszero(r) && return nothing
        e = exponent(r)
        B[j, :] .= _ldexp.(view(B, j, :), -e)
        E += e
    end
    return E
end

# Samples needed for a Hoeffding half-width atol, with log of the bound R on |X|.
function _estimate_samples(logR::Float64, atol::Real, δ::Float64, complex::Bool)
    c = complex ? 2.0 : 1.0          # √2 on the half-width, squared
    logN = log(2 * c * log((complex ? 4 : 2) / δ)) + 2 * (logR - log(atol))
    logN > log(2.0^62) && throw(ArgumentError(
        "atol = $atol needs about $(_sig(exp(logN), 2)) samples, more than can be " *
        "drawn; the guaranteed error of this estimator shrinks only as 1/√N times " *
        "‖A‖₂ⁿ (see the docstring)"))
    return max(2, ceil(Int, exp(logN)))
end

"""
    permanent_estimate(A; nsamples = 10^6, atol = nothing, conf = 0.99, seed = nothing,
                       threads = true)

A randomised estimate of the permanent of the square matrix `A`, for matrices too large
for [`permanent`](@ref). Returns a named tuple
`(; estimate, stderr, bound, conf, nsamples, seed)`.

The estimator is Gurvits': for x uniform on ``\\{\\pm 1\\}^n``,
``X = \\prod_i x_i \\prod_j (Ax)_j`` has mean ``\\operatorname{per}(A)`` (Glynn's formula
with its sum over sign vectors sampled instead of enumerated), and
``|X| \\le \\|A\\|_2^n``. `estimate` is the mean of `nsamples` independent samples.

* `stderr`: the sample standard error, ``\\sqrt{\\operatorname{Var}(X)/N}`` (real and
  imaginary parts together). It is the typical size of the error.
* `bound`: a half-width that holds with probability at least `conf` for every matrix,
  from Hoeffding's inequality and ``|X| \\le R``, with ``R`` the smaller of
  ``\\|A\\|_2^n`` and ``\\prod_j \\|a_{j,:}\\|_1`` (``\\|A\\|_2`` is bounded from above
  rigorously). It is usually much larger than `stderr`.
* `atol`: choose `nsamples` before sampling so that `bound ≤ atol`. Fixing the number
  of samples in advance keeps `bound` valid.
* `seed`: the seed of the built-in generator (xoshiro256++). The result depends only on
  `A`, `nsamples` and `seed`: it is the same for any number of threads and any Julia
  version. Without a seed, one is drawn from the clock and returned, so a run can be
  repeated.

The error is **additive**: it scales with ``\\|A\\|_2^n / \\sqrt{N}``, not with the
permanent. A relative error is out of reach whenever the permanent is much smaller than
``\\|A\\|_2^n``, as for unitary matrices: for a 24 × 24 Haar-random unitary
(``|\\operatorname{per}| \\approx 10^{-7}``) a 1 % relative error would need about
``10^{14}`` samples, while `permanent` computes the value exactly in a few hundredths of
a second. Use `permanent` whenever it finishes in time (see
[`MatrixPermanents.plan`](@ref)); use `permanent_estimate` beyond that, for an estimate
with honest error bars.

Integer and rational matrices are converted to `Float64`. Square matrices only.

# Examples

```jldoctest
julia> r = permanent_estimate(ones(10, 10) ./ 10; nsamples = 10^6, seed = 1);

julia> abs(r.estimate - permanent(ones(10, 10) ./ 10)) < 5r.stderr
true
```
"""
function permanent_estimate(A::AbstractMatrix; nsamples::Union{Nothing, Integer} = nothing,
                            atol::Union{Nothing, Real} = nothing, conf::Real = 0.99,
                            seed::Union{Nothing, Integer} = nothing, threads::Bool = true)
    0 < conf < 1 || throw(ArgumentError("conf must lie strictly between 0 and 1; got $conf"))
    nsamples !== nothing && atol !== nothing &&
        throw(ArgumentError("give nsamples or atol, not both"))
    atol !== nothing && !(atol > 0) && throw(ArgumentError("atol must be positive; got $atol"))
    nsamples !== nothing && nsamples < 2 &&
        throw(ArgumentError("nsamples must be at least 2 (for a standard error); got $nsamples"))
    seed64 = seed === nothing ? last(_splitmix64(UInt64(time_ns()))) : seed % UInt64
    B = _estimate_input(A)
    F = eltype(B)
    cplx = F <: Complex
    n = size(B, 1)
    δ = 1.0 - Float64(conf)
    N0 = nsamples === nothing ? 0 : Int(nsamples)
    exact(v) = (; estimate = v, stderr = 0.0, bound = 0.0, conf = Float64(conf),
                nsamples = N0, seed = seed64)
    n == 0 && return exact(one(F))
    n == 1 && return exact(B[1, 1])
    E = _estimate_scale!(B)
    (E === nothing || any(j -> all(iszero, view(B, :, j)), 1:n)) && return exact(zero(F))
    logR = min(n * _log_opnorm_bound(B), _log_rowsum_bound(B)) + E * log(2.0)
    N = atol !== nothing ? _estimate_samples(logR, atol, δ, cplx) :
        nsamples === nothing ? 10^6 : N0
    # Fixed blocks of ESTIMATE_BLOCK samples, stream b for block b, sums in block order.
    L = ESTIMATE_BLOCK
    nb = cld(N, L)
    S = Vector{F}(undef, nb)
    S2 = Vector{Float64}(undef, nb)
    blocklen(b) = b < nb ? L : N - (nb - 1) * L
    ntasks = threads ? min(Threads.nthreads(), nb) : 1
    if ntasks == 1
        for b in 1:nb
            S[b], S2[b] = _estimate_block(B, seed64, b, blocklen(b))
        end
    else
        tasks = Vector{Task}(undef, ntasks)
        for t in 1:ntasks
            tasks[t] = Threads.@spawn for b in t:ntasks:nb
                S[b], S2[b] = _estimate_block(B, seed64, b, blocklen(b))
            end
        end
        foreach(wait, tasks)
    end
    s, s2 = S[1], S2[1]
    for b in 2:nb
        s += S[b]
        s2 += S2[b]
    end
    μ = s / N
    var = max(s2 / N - abs2(μ), 0.0) * N / (N - 1)
    halfwidth = sqrt(2 * log((cplx ? 4 : 2) / δ) / N) * (cplx ? sqrt(2.0) : 1.0)
    return (; estimate = _ldexp(μ, E), stderr = ldexp(sqrt(var / N), E),
            bound = exp(logR) * halfwidth, conf = Float64(conf), nsamples = N, seed = seed64)
end

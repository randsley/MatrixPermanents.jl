# `logpermanent`: the permanent on a logarithmic scale, for values beyond the range of
# the element type (per(Jₙ) = n! overflows Float64 from n = 171).
#
# • Exact element types (integers, rationals, Gaussian integers): the permanent is
#   computed exactly in a wide type (BigInt), then its logarithm is taken.
# • Floating point: the matrix is split as `permanent` splits it (fine
#   Dulmage–Mendelsohn blocks, or connected components), and each block is computed as
#   S·2^e with its rows scaled by powers of two so that nothing can overflow
#   (`_field_parts` with `_range_scale`); the logarithms of the blocks are added. A block
#   whose scaled value underflows is recomputed in BigFloat, whose exponent range is
#   practically unbounded. A non-negative block that is badly scaled is balanced first
#   (`_balance`): its permanent is a sum of positive products, but the inclusion–exclusion
#   formulas subtract terms that can exceed it by many orders of magnitude.

"""
    logpermanent(A::AbstractMatrix; method = :auto, threads = true) -> (logabs, sign)
    logpermanent(::Type{T}, A::AbstractMatrix; kwargs...)

The permanent of `A` on a logarithmic scale: `logabs` ``= \\log|\\operatorname{per}(A)|``
(natural logarithm) and `sign`, with ``\\operatorname{per}(A) =``
`sign * exp(logabs)`. For a real matrix `sign` is `1`, `-1` or `0`; for a complex
matrix it is the phase ``\\operatorname{per}(A)/|\\operatorname{per}(A)|``, a complex
number of modulus 1. A zero permanent gives `(-Inf, 0)`.

This reaches permanents far beyond the range of the element type: `permanent` of a
200×200 matrix of ones overflows `Float64`, `logpermanent` returns ``\\log 200!``.

* **Exact element types** (integers, rationals, Gaussian integers, `Complex` of these):
  the permanent is computed exactly, in `BigInt` arithmetic where it needs more than the
  element type, and its logarithm is taken once. `logabs` and `sign` are `Float64`
  (`ComplexF64` for the phase).
* **Floating point**: the matrix is split into blocks as `permanent` splits it, and the
  logarithms of the blocks are added. Each block is computed with its rows scaled by
  powers of two, exactly, so that no term or partial sum can overflow. The digits are
  those `permanent` would compute (the scaling changes exponents only), except for a
  square non-negative block in `Float64` or narrower whose entries differ widely in size:
  its rows and columns are then balanced, again by powers of two, so that the result
  keeps its accuracy where `permanent` can lose it to cancellation. A block whose scaled
  value underflows is recomputed in `BigFloat`. `logabs` is `Float64` (`BigFloat` for
  `BigFloat` input).

`method` and `threads` are as for [`permanent`](@ref); the decomposition into blocks is
part of `:auto`. Other element types (a ring such as ℤ/8ℤ, or a semiring) have no
logarithm: use `permanent`. The second form converts the entries of `A` to `T` first.

# Examples

```jldoctest
julia> logpermanent([1 2; 3 4])                   # per = 10
(2.302585092994046, 1.0)

julia> logpermanent([1 -2; 3 4])                 # per = 4 - 6 = -2
(0.6931471805599453, -1.0)

julia> logpermanent([1 1; 1 -1])                  # per = -1 + 1 = 0
(-Inf, 0.0)

julia> l, s = logpermanent(ones(200, 200));      # 200! ≈ 7.9e374 overflows Float64

julia> l ≈ sum(log, 1:200), s
(true, 1.0)

julia> permanent(ones(200, 200))
Inf

julia> logpermanent(BigInt, ones(Int, 30, 30))[1] ≈ log(factorial(big(30)))
true

julia> logpermanent([1 1im; 1im 1])               # per = 1 + i² = 0
(-Inf, 0.0 + 0.0im)

julia> logpermanent([2 1im; 1im 2])              # per = 4 - 1 = 3
(1.0986122886681098, 1.0 + 0.0im)
```
"""
function logpermanent(A::AbstractMatrix; method::Symbol = :auto, threads::Bool = true)
    _check_method(method)
    return _logpermanent(_dense_wide(A), method, threads)
end

logpermanent(::Type{T}, A::AbstractMatrix; kwargs...) where {T <: Number} =
    logpermanent(_convert_entries(T, A); kwargs...)

# Exact types: exactly, in the wide result type, then the logarithm.
function _logpermanent(A::Matrix{T}, method::Symbol,
                       threads::Bool) where {T <: Union{Integer, Complex{<:Integer}, Rational}}
    return _log_sign(_permanent(A, method, threads, _wide_result(_result_type(T))))
end

# Complex rationals: exactly, in Complex{Rational{BigInt}}.
_logpermanent(A::Matrix{Complex{Rational{T}}}, method::Symbol, threads::Bool) where {T} =
    _log_sign(_permanent(convert(Matrix{Complex{Rational{BigInt}}}, A), method, threads))

function _logpermanent(A::Matrix{T}, method::Symbol, threads::Bool) where {T}
    _loggable(T) ||
        throw(ArgumentError("logpermanent needs real or complex numbers; element type $T " *
                            "has no logarithm. Use permanent(A)"))
    C = _compute_type(T)
    L = real(C)
    isempty(A) && return _log_sign(one(C))
    m, n = size(A)
    blocks = nothing
    if method === :auto && any(iszero, A)
        if m == n && n >= 2
            dm = _fine_decomposition(A)
            dm.matched || return _log_sign(zero(C))
            length(dm.blocks) > 1 && (blocks = dm.blocks)
        elseif m >= 4
            comps = _components(A)
            any(rc -> length(rc[1]) > length(rc[2]), comps) && return _log_sign(zero(C))
            length(comps) > 1 && (blocks = comps)
        end
    end
    blocks === nothing && return _logfield(A, method, threads)
    l = zero(L)
    s = one(C)
    for (r, c) in blocks
        lb, sb = _logfield(A[r, c], :auto, threads)
        iszero(sb) && return _log_sign(zero(C))
        l += lb
        s *= sb
    end
    return l, _unit(s)
end

_loggable(::Type{<:Union{AbstractFloat, Complex{<:AbstractFloat}}}) = true
_loggable(::Type) = false

# Products of phases drift from modulus 1 by rounding; renormalise.
_unit(s::Real) = s
_unit(z::Complex) = z / abs(z)

# One block in floating point: S·2^e with the rows range-scaled; recomputed in BigFloat
# if S underflows (zero or subnormal) in a machine type.
function _logfield(A0::Matrix{T}, method::Symbol, threads::Bool) where {T}
    C = _compute_type(T)
    L = real(C)
    A, k = _balance(C === T ? A0 : convert(Matrix{C}, A0))
    S, e = _field_parts(A, method, threads, true)
    if C <: Union{Base.IEEEFloat, Complex{<:Base.IEEEFloat}} && isfinite(S) &&
       (iszero(S) || abs(S) < floatmin(L))
        Sb, eb = _field_parts(convert(Matrix{_big_type(C)}, A), method, threads, true)
        lb, sb = _log_sign(Sb)
        return L(lb + (eb + k) * log(big(2))), C(sb)
    end
    l, s = _log_sign(S)
    return l + (e + k) * log(L(2)), s
end

# A badly scaled non-negative square matrix, balanced: `(B, k)` with per(A) = 2^k·per(B),
# where B is A with rows and columns multiplied by the powers of two nearest to its
# Sinkhorn scale factors. B is within a factor 2 per row and column of doubly stochastic,
# so per(B) is not small against the terms of the inclusion–exclusion formulas. The
# scaling is exact (an entry that underflows is negligible in per(B)), and equal rows or
# columns stay equal. Entries on no perfect matching contribute nothing and are dropped.
# Matrices that need no balancing are returned as they are, so their digits do not change.
_balance(A::Matrix) = (A, 0)
function _balance(A::Matrix{T}) where {T <: Base.IEEEFloat}
    n = size(A, 1)
    (n == size(A, 2) && n >= 2) || return A, 0
    lo, hi = T(Inf), zero(T)
    for x in A
        (isfinite(x) && x >= 0) || return A, 0
        iszero(x) || (lo = min(lo, x); hi = max(hi, x))
    end
    hi / BALANCE_MIN_RATIO > lo || return A, 0
    s = _nonnegative_support(A, "logpermanent")
    s.matched || return A, 0
    logr, logc, _, _ = _sinkhorn(s, BALANCE_TOL, BALANCE_MAXITER)
    r = round.(Int, logr ./ log(2))
    c = round.(Int, logc ./ log(2))
    spread(t) = maximum(t) - minimum(t)
    max(spread(r), spread(c)) >= BALANCE_MIN_SPREAD || return A, 0
    B = zeros(T, n, n)
    for e in eachindex(s.col)
        i, j = s.row[e], s.col[e]
        B[i, j] = _ldexp(A[i, j], r[i] + c[j])
    end
    return B, -(sum(r) + sum(c))
end

_big_type(::Type{<:Real}) = BigFloat
_big_type(::Type{<:Complex}) = Complex{BigFloat}

# (log|x|, sign or phase) of a number, in Float64 for exact types.
_log_sign(x::AbstractFloat) = (log(abs(x)), sign(x))
_log_sign(z::Complex{<:AbstractFloat}) =
    iszero(z) ? (log(abs(z)), zero(z)) : (log(abs(z)), z / abs(z))
_log_sign(x::Integer) = (Float64(log(abs(big(x)))), Float64(sign(x)))
_log_sign(q::Rational) =
    (Float64(log(abs(big(numerator(q)))) - log(big(denominator(q)))), Float64(sign(q)))
function _log_sign(z::Complex{<:Union{Integer, Rational}})
    iszero(z) && return (-Inf, zero(ComplexF64))
    a = sqrt(BigFloat(abs2(big(real(z))) + abs2(big(imag(z)))))
    return Float64(log(a)), ComplexF64(BigFloat(real(z)) / a, BigFloat(imag(z)) / a)
end

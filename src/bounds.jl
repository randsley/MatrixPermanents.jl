# A priori bounds on |per(A)| for matrices of (Gaussian) integers. They pick the
# narrowest machine word in which a wrapping computation still determines the exact
# result.
#
# • Row sums (m ≤ n):    |per(A)| ≤ per(|A|) ≤ Π_i Σ_j |a_ij|.
#   Every injective map is one of the maps counted by expanding the product.
# • Column sums (m = n): the same bound for Aᵀ, since per(A) = per(Aᵀ).
# • Carlen–Lieb–Loss (m = n): |per(A)| ≤ n!/n^{n/2} · Π_i ‖a_{i·}‖₂, and the same with
#   columns (Carlen, Lieb & Loss 2006). It is tight for the all-ones matrix J_n, where it
#   gives n!, while the row-sum bound gives nⁿ.
#
# The bounds are evaluated in Float64, as sums of base-2 logarithms of per-line sums
# and norms, so they never overflow. Each converted entry, sum, square root and
# logarithm carries a relative error of at most a few ulps, so the accumulated error of
# the logarithm is O((m+n)·eps·|log₂ B|) ≪ 1e-6. Adding 2e-6 to log₂ B (a factor of
# more than 1 + 1e-6) makes it a rigorous upper bound.

# log₂|x|, also for integers beyond the Float64 range (then the upper bound
# |x| < 2^ndigits(x, base = 2) is used).
function _log2abs(x::Integer)
    a = abs(Float64(x))
    return isfinite(a) ? log2(a) : Float64(ndigits(x; base = 2))
end
_log2abs(z::Complex{<:Integer}) = max(_log2abs(real(z)), _log2abs(imag(z))) + 0.5

"""
    _log2_magnitude_bound(A) -> Float64

`log₂` of a rigorous upper bound on `|per(A)|` for an integer or Gaussian-integer matrix
with `m ≤ n`: the minimum of the row-sum, column-sum and Carlen–Lieb–Loss bounds below,
computed in the log domain so that it never overflows. Returns `-Inf` exactly when a
row (or, for square A, a column) is zero, in which case the permanent is zero.
"""
function _log2_magnitude_bound(A::Matrix{<:Union{Integer, Complex{<:Integer}}})
    m, n = size(A)
    rows = _log2_line_bounds(A, m, n, false)
    rows === nothing && return -Inf
    bound = rows[1]
    if m == n
        cols = _log2_line_bounds(A, n, n, true)
        cols === nothing && return -Inf
        lcll = 0.0                     # log₂(n!/n^{n/2})
        for k in 1:n
            lcll += log2(k) - 0.5 * log2(n)
        end
        bound = min(bound, cols[1], lcll + rows[2], lcll + cols[2])
    end
    return bound + 2e-6                # relative margin (1 + 1e-6), see below
end

# (Σ_lines log₂ Σ|a|, Σ_lines log₂ ‖line‖₂) over the rows (or columns), or `nothing`
# if some line is zero. Sums that overflow Float64 fall back to n·max|a| and √n·max|a|.
function _log2_line_bounds(A::Matrix, nlines::Int, len::Int, cols::Bool)
    ls = 0.0
    lq = 0.0
    @inbounds for l in 1:nlines
        r = 0.0
        q = 0.0
        lmax = -Inf
        for t in 1:len
            x = cols ? A[t, l] : A[l, t]
            iszero(x) && continue
            a = _absf(x)
            r += a
            q += a * a
            lmax = max(lmax, _log2abs(x))
        end
        lmax == -Inf && return nothing
        ls += isfinite(r) ? log2(r) : lmax + log2(len)
        lq += isfinite(q) ? 0.5 * log2(q) : lmax + 0.5 * log2(len)
    end
    return ls, lq
end

_absf(x::Integer) = abs(Float64(x))
_absf(z::Complex{<:Integer}) = hypot(Float64(real(z)), Float64(imag(z)))

"""
    _magnitude_bound(A) -> Float64

`exp2` of [`_log2_magnitude_bound`](@ref): a rigorous upper bound on `|per(A)|`, `Inf`
when it exceeds the Float64 range and `0.0` exactly when the permanent is trivially zero.
"""
_magnitude_bound(A::Matrix{<:Union{Integer, Complex{<:Integer}}}) = exp2(_log2_magnitude_bound(A))

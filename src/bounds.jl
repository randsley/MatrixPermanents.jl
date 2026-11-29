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
# The bounds are evaluated in Float64. Each converted entry, sum, square root and
# product carries a relative error of at most a few ulps, so the accumulated relative
# error is O((m+n)·eps) ≪ 1e-6. The result is enlarged by a factor (1 + 1e-6), which
# makes it a rigorous upper bound. Overflow gives Inf, which simply selects BigInt.

_absf(x::Integer) = abs(Float64(x))
_absf(z::Complex{<:Integer}) = hypot(Float64(real(z)), Float64(imag(z)))

"""
    _magnitude_bound(A) -> Float64

A rigorous upper bound on `|per(A)|` for an integer or Gaussian-integer matrix with
`m ≤ n`. Returns `0.0` exactly when a row (or, for square A, a column) is zero, in which
case the permanent is zero.
"""
function _magnitude_bound(A::Matrix{<:Union{Integer, Complex{<:Integer}}})
    m, n = size(A)
    rowsum_bound = 1.0
    rownorm_prod = 1.0
    @inbounds for i in 1:m
        r = 0.0
        q = 0.0
        for j in 1:n
            a = _absf(A[i, j])
            r += a
            q += a * a
        end
        r == 0.0 && return 0.0
        rowsum_bound *= r
        rownorm_prod *= sqrt(q)
    end
    bound = rowsum_bound
    if m == n
        colsum_bound = 1.0
        colnorm_prod = 1.0
        @inbounds for j in 1:n
            c = 0.0
            q = 0.0
            for i in 1:n
                a = _absf(A[i, j])
                c += a
                q += a * a
            end
            c == 0.0 && return 0.0
            colsum_bound *= c
            colnorm_prod *= sqrt(q)
        end
        cll = 1.0                      # n! / n^{n/2}, accumulated without overflow
        sn = sqrt(Float64(n))
        for k in 1:n
            cll *= k / sn
        end
        bound = min(bound, colsum_bound, cll * rownorm_prod, cll * colnorm_prod)
    end
    return bound * (1 + 1e-6)
end

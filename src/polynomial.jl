# The permanental polynomial per(xI + A) by exact evaluation at x = 0, 1, …, n and Newton
# interpolation.

"""
    permanental_polynomial(A; threads = true) -> Vector

The coefficients ``c_0, \\dots, c_n`` of

```math
\\operatorname{per}(xI + A) = \\sum_{k=0}^{n} c_k\\, x^{n-k}
```

for a square matrix `A` with exact entries (integers, rationals, Gaussian integers,
complex rationals). ``c_0 = 1``, ``c_1 = \\operatorname{tr} A``, ``c_n =
\\operatorname{per}(A)``, and ``c_k`` is the sum of the permanents of the ``k \\times k``
principal submatrices. With ``x = 1/\\lambda`` these are the coefficients of
``\\operatorname{per}(I + \\lambda A) = \\sum_k c_k \\lambda^k``.

`per(xI + A)` is computed exactly at ``x = 0, 1, \\dots, n`` (``n + 1`` calls of
[`permanent`](@ref), in `BigInt`, `Rational{BigInt}` or their complex forms) and
interpolated by Newton's forward differences, exactly. The coefficients are returned in
that wide type. Floating-point matrices are refused, as interpolating from ``n + 1``
values is ill-conditioned: convert first, e.g. `permanental_polynomial(rationalize.(A))`.

```jldoctest
julia> permanental_polynomial([1 2; 3 4])    # (x + 1)(x + 4) + 6 = x² + 5x + 10
3-element Vector{BigInt}:
  1
  5
 10

julia> permanental_polynomial(ones(Int, 3, 3)) # cₖ = C(3, k) k!
4-element Vector{BigInt}:
 1
 3
 6
 6
```
"""
function permanental_polynomial(A::AbstractMatrix; threads::Bool = true)
    m, n = size(A)
    m == n || throw(ArgumentError("permanental_polynomial needs a square matrix; got $m×$n"))
    S = _numeric_type(_concrete_eltype(A))
    _haf_exact(S) || throw(ArgumentError(
        "permanental_polynomial needs exact entries (integers, rationals, Gaussian " *
        "integers); element type $S is not supported. Interpolation from floating-point " *
        "values is ill-conditioned: convert first, e.g. permanental_polynomial(rationalize.(A))"))
    W = _wide_result(_result_type(S))
    D = Matrix{W}(undef, n, n)
    for (jj, j) in enumerate(axes(A, 2)), (ii, i) in enumerate(axes(A, 1))
        D[ii, jj] = convert(W, A[i, j])
    end
    vals = Vector{W}(undef, n + 1)
    for x in 0:n
        M = copy(D)
        for i in 1:n
            M[i, i] += x
        end
        vals[x + 1] = permanent(M; threads)
    end
    # Forward differences: d[k + 1] = Δᵏ p(0); Newton coefficients Δᵏ p(0) / k!.
    d = copy(vals)
    for k in 1:n, j in (n + 1):-1:(k + 1)
        d[j] = d[j] - d[j - 1]
    end
    # p(x) = Σₖ aₖ x(x - 1)⋯(x - k + 1); expand in powers of x (ascending).
    poly = zeros(W, n + 1)
    basis = zeros(W, n + 1)
    basis[1] = one(W)
    for k in 0:n
        a = _exact_div(d[k + 1], factorial(big(k)))
        for i in 1:(k + 1)
            poly[i] += a * basis[i]
        end
        k == n && break
        for i in (k + 2):-1:1                    # basis *= (x - k)
            basis[i] = (i > 1 ? basis[i - 1] : zero(W)) - k * basis[i]
        end
    end
    return reverse(poly)
end

"""
    permanent(A::AbstractMatrix; method = :auto, threads = true)
    permanent(::Type{T}, A::AbstractMatrix; kwargs...)

The permanent of the m×n matrix `A`,

```math
\\operatorname{per}(A) = \\sum_{\\sigma : [m] \\hookrightarrow [n]} \\prod_{i=1}^{m} a_{i,\\sigma(i)}
\\qquad (m \\le n),
```

the sum over all injective maps from rows to columns. For square matrices this is the sum
over all permutations. For ``m > n``, ``\\operatorname{per}(A) = \\operatorname{per}(A^{\\mathsf T})``.
An empty matrix (``0 × n`` or ``m × 0``) has permanent 1. The second form converts the
entries of `A` to `T` first, e.g. `permanent(BigInt, A)`.

# Methods

| `method` | formula | terms | requires |
|:---------|:--------|:------|:---------|
| `:naive` | definition, depth-first row expansion | ``\\sum_{i\\le m} n!/(n-i)!`` | — |
| `:ryser` | Ryser (1963), Gray-code order | ``2^n`` | ring operations only |
|          | Nijenhuis–Wilf (1978) halved form (square, exact halving) | ``2^{n-1}`` | exact ``x/2`` |
| `:glynn` | Glynn (2010) / Balasubramanian–Bax–Franklin–Glynn, Gray-code order | ``2^{n-1}`` | exact ``x/2``, or integers |
| `:dft`   | Fonollosa (2026) discrete-Fourier formula, modulo primes ``p \\equiv 1 \\pmod{2^n}`` | ``2^n`` | exact inputs (cross-check) |
| `:auto`  | cheapest of `:naive`, `:ryser`, `:glynn` by a calibrated cost model | | |

Each Gray-code step updates the m running row sums with one column and forms their
product, in O(m) work and with no allocation. Square formulas:

```math
\\operatorname{per}(A) = (-1)^n \\sum_{S\\subseteq[n]} (-1)^{|S|} \\prod_{i=1}^n \\sum_{j\\in S} a_{ij}
\\quad\\text{(Ryser)},
```

```math
\\operatorname{per}(A) = \\frac{1}{2^{n-1}} \\sum_{\\delta\\in\\{\\pm1\\}^n,\\ \\delta_n=1}
\\Bigl(\\prod_{k}\\delta_k\\Bigr) \\prod_{i=1}^n \\sum_{j=1}^n \\delta_j a_{ij}
\\quad\\text{(Glynn)}.
```

Rectangular matrices (``m < n``) use Ryser's rectangular formula

```math
\\operatorname{per}(A) = \\sum_{S\\subseteq[n],\\,|S|\\le m} (-1)^{m-|S|}\\binom{n-|S|}{m-|S|}
\\prod_{i=1}^m \\sum_{j\\in S} a_{ij},
```

or the rectangular Glynn formula. That formula pads `A` with ``n-m`` rows of ones
(Masschelein, Richer & Ayers 2025) and folds the padding into a popcount weight:

```math
\\operatorname{per}(A) = \\frac{1}{2^{n-1}(n-m)!} \\sum_{\\delta,\\ \\delta_n=1}
(-1)^{c(\\delta)} \\bigl(n-2c(\\delta)\\bigr)^{n-m} \\prod_{i=1}^m \\sum_{j} \\delta_j a_{ij},
\\qquad c(\\delta) = \\#\\{j:\\delta_j=-1\\}.
```

For random Gaussian matrices, rectangular Glynn is also the more accurate floating-point
method: about 2e-12 relative error at 12×20, against 1e-10 for rectangular Ryser.

`:dft` is an independent exact method, intended for cross-checking, and is never chosen
by `:auto`. With ``\\omega`` of order ``N = 2^n`` it evaluates

```math
\\operatorname{per}(A) = \\frac{1}{N} \\sum_{r=0}^{N-1} \\omega^{r}
\\prod_{i=1}^{n} \\sum_{j=0}^{n-1} a_{ij}\\, \\omega^{2^j r}
```

in ``\\mathbb{F}_p`` for word primes ``p \\equiv 1 \\pmod{2^n}``, visiting the points in a
Gray-code order in which an average step changes two of the ``\\omega^{2^j r}``. It does
about five times the work of `:glynn`. It applies to integer, Gaussian-integer and
rational matrices up to roughly ``n \\approx 24`` (beyond that there are too few such
primes below ``2^{31}``).

# Exactness and result type

* **Integers** (`Bool`, `Int8`…`Int128`, unsigned types, `BigInt`, and `Complex` of
  these). The result is exact and has type `promote_type(T, Int)`, so `Bool`/`Int8` give
  `Int`, `Int128` gives `Int128` and `BigInt` gives `BigInt`. Internally, an a priori
  bound ``B \\ge |\\operatorname{per}(A)|`` (row/column sums, Carlen–Lieb–Loss) selects
  the narrowest accumulator that determines the result exactly: wrapping `Int64`,
  wrapping `Int128`, or, beyond 128 bits, multi-modular arithmetic. Machine arithmetic
  wraps modulo ``2^w``, so intermediate overflow is harmless, and Glynn's division by
  ``2^{n-1}`` becomes an exact shift, valid whenever ``B < 2^{w-n}``. The wide tier runs
  the same formula modulo ``K \\approx \\log_2(2B)/31`` primes ``p < 2^{31}`` at once
  (Montgomery arithmetic, vectorised across primes; Gaussian integers use the two
  embeddings ``i \\mapsto \\pm\\sqrt{-1} \\bmod p``) and reconstructs the result by the
  Chinese remainder theorem. In-place GMP arithmetic remains only as a fallback for bounds
  beyond ``2^{126\\,900}``. **Int overflow:** the computation itself never
  overflows. If the exact permanent does not fit in the result type, an `OverflowError`
  is thrown instead of returning a wrapped value; use `permanent(BigInt, A)` to get it.
* **Rationals.** Rows are scaled to integers by the lcm of their denominators, the
  integer permanent is computed exactly, and the result is divided back. The result is a
  `Rational` of the input's integer type. An `OverflowError` is thrown if it does not fit.
* **Floating point** (`Float16/32/64`, `BigFloat` and complex versions). The result type
  is the input type. `Float16`/`Float32` are accumulated in `Float64`.
* **Other `Number` types** use only `+`, `-`, `*`, `zero` and `one` (Ryser, naive), so
  any commutative ring works. Glynn is available when
  `MatrixPermanents.exact_halving(T)` is true.

# Threads

With `threads = true` and Julia started with several threads (`julia -t auto`), the
Gray-code sequence is cut into contiguous blocks that are summed in parallel. Each block
initialises its row sums from the Gray code at its first index. The block layout depends
only on the matrix size, never on the thread count, and block sums are reduced in a fixed
order. Results are therefore bitwise identical for any number of threads, including
`threads = false`, for floating point as well as exact types.

# Examples

```jldoctest
julia> permanent([1 2; 3 4])
10

julia> permanent(ones(Int, 20, 20)) == factorial(20)
true

julia> permanent([1 2 3; 4 5 6])          # 2×3: sum over injective maps
58

julia> permanent([1//2 1//3; 1//5 1//7])
29//210

julia> permanent(BigInt, ones(Int, 25, 25)) == factorial(big(25))
true
```

# References

* H. J. Ryser, *Combinatorial Mathematics*, Carus Math. Monographs 14, MAA (1963).
* A. Nijenhuis and H. S. Wilf, *Combinatorial Algorithms*, 2nd ed., Academic Press
  (1978), ch. 23.
* K. Balasubramanian, *Combinatorics and diagonals of matrices*, PhD thesis, Indian
  Statistical Institute (1980); E. Bax and J. Franklin, *A finite-difference sieve to
  count paths and cycles by length*, Inf. Process. Lett. 60 (1996); D. G. Glynn,
  *The permanent of a square matrix*, Eur. J. Combin. 31 (2010) 1887–1891.
* E. Carlen, E. H. Lieb and M. Loss, *An inequality of Hadamard type for permanents*,
  Methods Appl. Anal. 13 (2006) 1–17.
* C. Masschelein, M. Richer and P. W. Ayers, *Optimizing and benchmarking the
  computation of the permanent of general matrices*, arXiv:2510.03421 (2025).
* J. A. R. Fonollosa, *Ryser, Glynn, and the discrete Fourier transform: orthogonal
  schemes for the permanent*, arXiv:2607.09949 (2026); *Minimum modulus for the unique
  multiset-sum problem*, arXiv:2607.08366 (2026).
* P. L. Montgomery, *Modular multiplication without trial division*, Math. Comp. 44
  (1985) 519–521; H. L. Garner, *The residue number system*, IRE Trans. Electron.
  Comput. EC-8 (1959) 140–147.
"""
function permanent(A::AbstractMatrix; method::Symbol = :auto, threads::Bool = true)
    method in METHODS ||
        throw(ArgumentError("unknown method :$method; expected one of $(join(map(repr, METHODS), ", "))"))
    return _permanent(_dense_wide(A), method, threads)
end

permanent(::Type{T}, A::AbstractMatrix; kwargs...) where {T <: Number} =
    permanent(_convert_entries(T, A); kwargs...)

function _convert_entries(::Type{T}, A::AbstractMatrix) where {T}
    B = Matrix{T}(undef, size(A))
    for (k, a) in enumerate(A)
        B[k] = convert(T, a)
    end
    return B
end

# Concrete numeric element type for a matrix whose eltype is abstract (e.g. Matrix{Any}).
function _concrete_eltype(A::AbstractMatrix)
    T = eltype(A)
    isconcretetype(T) && T <: Number && return T
    isempty(A) && return T <: Number && T !== Union{} ? T : Int
    return mapreduce(typeof, promote_type, A)
end

_numeric_type(::Type{T}) where {T} = T
_numeric_type(::Type{<:AbstractIrrational}) = Float64

# Dense copy with m ≤ n (transposing if needed). The copy costs O(mn), negligible next
# to the exponential computation, and lets every kernel work on `Matrix` with unit-stride
# columns, whatever the input array type (views, adjoints, sparse, offset axes).
function _dense_wide(A::AbstractMatrix)
    S = _concrete_eltype(A)
    S <: Number || throw(ArgumentError("permanent requires a matrix of numbers; got element type $S"))
    T = _numeric_type(S)
    r, c = size(A)
    B = r <= c ? Matrix{T}(undef, r, c) : Matrix{T}(undef, c, r)
    for (jj, j) in enumerate(axes(A, 2)), (ii, i) in enumerate(axes(A, 1))
        x = convert(T, A[i, j])
        if r <= c
            B[ii, jj] = x
        else
            B[jj, ii] = x
        end
    end
    return B
end

_result_type(::Type{T}) where {T <: Integer} = promote_type(T, Int)
_result_type(::Type{Complex{T}}) where {T <: Integer} = Complex{promote_type(T, Int)}
_result_type(::Type{Rational{T}}) where {T} = Rational{promote_type(T, Int)}
_result_type(::Type{T}) where {T <: Number} = T

function _permanent(A::Matrix{T}, method::Symbol, threads::Bool) where {T <: Number}
    R = _result_type(T)
    isempty(A) && return one(R)
    return _dispatch(A, R, method, threads)
end

_dispatch(A::Matrix{<:Union{Integer, Complex{<:Integer}}}, ::Type{R}, method, threads) where {R} =
    _permanent_exact(A, R, method, threads)
_dispatch(A::Matrix{<:Rational}, ::Type{R}, method, threads) where {R} =
    _permanent_rational(A, R, method, threads)
_dispatch(A::Matrix, ::Type{R}, method, threads) where {R} =
    _permanent_field(A, R, method, threads)

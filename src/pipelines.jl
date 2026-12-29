# Element-type pipelines. Each takes a dense m×n matrix with 1 ≤ m ≤ n, picks a method,
# runs it in a suitable computation type and converts the result to the result type R.

const METHODS = (:auto, :naive, :ryser, :glynn, :dft, :multiset, :multiset_dp, :frontier, :treewidth)
const STRUCTURED = (:multiset, :multiset_dp, :frontier, :treewidth)

# ------------------------------------------------------------------ cost model

# Bits of the Gray code used by a method. `halved` selects the Nijenhuis–Wilf form of
# square Ryser.
function _gray_bits(alg::Symbol, m::Int, n::Int, halved::Bool)
    alg === :glynn && return n - 1
    return (halved && m == n) ? n - 1 : n
end

# Estimated cost in units (one element update or multiply in the Gray loop). Gray methods
# cost a fixed setup, plus per step a fixed overhead and m updates, plus m multiplies for
# every step whose weight is nonzero. Naive costs one unit-scaled scan per column per
# internal node of the expansion tree.
function _base_cost(alg::Symbol, m::Int, n::Int, halved::Bool)
    alg === :naive && return NAIVE_SCAN_COST * _naive_scans(m, n)
    steps = exp2(_gray_bits(alg, m, n, halved))
    products = steps
    if alg === :ryser && m < n                 # only subsets with |S| ≤ m are multiplied
        products = 0.0
        for c in 0:m
            products += _binomial_float(n, c)
        end
    end
    return GRAY_SETUP_COST + steps * (GRAY_STEP_COST + m) + products * m
end

# binomial(n, k) in Float64 (cannot overflow; used only for cost estimates).
function _binomial_float(n::Int, k::Int)
    b = 1.0
    for i in 1:k
        b = b * (n - k + i) / i
    end
    return b
end

function _check_gray_size(alg::Symbol, m::Int, n::Int, halved::Bool)
    alg in STRUCTURED && return nothing        # these check their own limits
    if alg !== :naive && _gray_bits(alg, m, n, halved) > MAX_GRAY_BITS
        throw(ArgumentError("method = :$alg is limited to matrices with at most " *
                            "$(MAX_GRAY_BITS) columns (got $m×$n); its cost is " *
                            "proportional to 2^n"))
    end
    return nothing
end

_feasible(alg::Symbol, m::Int, n::Int, halved::Bool) =
    alg === :naive || _gray_bits(alg, m, n, halved) <= MAX_GRAY_BITS

# Structure-aware candidates, considered by `:auto` only when the best dense method
# costs more than STRUCTURE_MIN_COST (so small matrices skip the O(mn) analysis).
# `wcost(alg)` is the relative cost of the accumulator for that method, and `glynn`
# whether the multiset series runs in its Glynn form (floating point). Returns the
# cheaper of (best, cost) and the structured methods. When `:frontier` or `:treewidth`
# wins, its plan is stored in `dec.plan`, so the run does not plan again; every cost
# compared is recorded in `dec.costs`.
function _consider_structured(A::Matrix, best::Symbol, cost::Float64, wcost, glynn::Bool,
                              dec::_Decision = _Decision())
    cost <= STRUCTURE_MIN_COST && return best, cost
    c = _multiset_cost(A, glynn) * wcost(:multiset)
    push!(dec.costs, :multiset => c)
    c < cost && ((best, cost) = (:multiset, c))
    c, fp = _frontier_cost(A)
    c *= wcost(:frontier)
    push!(dec.costs, :frontier => c)
    if c < cost
        best, cost = :frontier, c
        dec.plan = fp
    end
    w = wcost(:treewidth)
    c, td = _treewidth_cost(A, cost / w)    # Inf when not planned (cannot win)
    push!(dec.costs, :treewidth => c * w)
    if c * w < cost
        best, cost = :treewidth, c * w
        dec.plan = td
    end
    return best, cost
end

# --------------------------------------------------------- exact integer pipeline

_with_word(::Type{<:Integer}, ::Type{W}) where {W} = W
_with_word(::Type{<:Complex}, ::Type{W}) where {W} = Complex{W}

_wrap(::Type{W}, x::Integer) where {W <: Base.BitInteger} = x % W
_wrap(::Type{BigInt}, x::Integer) = BigInt(x)
_wrap(::Type{Complex{W}}, z::Complex{<:Integer}) where {W} = Complex{W}(_wrap(W, real(z)), _wrap(W, imag(z)))

# Required accumulator width for a final exact division by 2^k: 64, 128, or 0 (BigInt).
# The wrapping series determines S = 2^k·o·P modulo 2^w, so P is recovered exactly
# whenever |P| < 2^(w-k-1).
function _required_width(B::Float64, k::Int)
    B < exp2(63 - k) && return 64
    B < exp2(127 - k) && return 128
    return 0
end

# Relative cost of an accumulator tier. Width 0 is the wide tier: the multi-modular
# kernel with K word primes (`modular.jl`), or GMP when the bound exceeds the prime table.
function _width_cost(bits::Int, split::Bool, K::Union{Nothing, Int})
    bits == 64 && return 1.0
    bits == 128 && return split ? INT128_SPLIT_COST : INT128_COST
    return K === nothing ? BIGINT_COST : MOD_BASE_COST + MOD_LANE_COST * K
end

# Power of two k in the final division by 2^k·o (o odd; only rectangular Glynn has o > 1).
_exact_shift(alg::Symbol, m::Int, n::Int) = alg === :glynn ? _glynn_shift(m, n) : 0

# Choose method and accumulator width. `split` is whether the split-word Int128 kernel
# applies. It is evaluated lazily, only when some candidate needs 128 bits. `K` is the
# number of primes for the wide tier (`nothing`: beyond the prime table, use GMP).
function _select_exact(method::Symbol, A::Matrix, B::Float64, K::Union{Nothing, Int},
                       dec::_Decision = _Decision())
    m, n = size(A)
    if method !== :auto
        method in STRUCTURED && return method, 0, _required_width(B, 0)
        _check_gray_size(method, m, n, false)
        k = _exact_shift(method, m, n)
        return method, k, _required_width(B, k)
    end
    split = 0                                  # 0: unknown, 1: no, 2: yes
    best = :naive
    k = 0
    bits = _required_width(B, 0)
    cost = _base_cost(:naive, m, n, false) * _width_cost(bits, false, nothing)
    push!(dec.costs, :naive => cost)
    for alg in (:glynn, :ryser)
        _feasible(alg, m, n, false) || continue
        ka = _exact_shift(alg, m, n)
        ba = _required_width(B, ka)
        if ba == 128 && split == 0
            split = _lane_layout(A) === nothing ? 1 : 2
        end
        ca = _base_cost(alg, m, n, false) * _width_cost(ba, split == 2, K)
        push!(dec.costs, alg => ca)
        if ca < cost
            best, k, bits, cost = alg, ka, ba, ca
        end
    end
    b0 = _required_width(B, 0)
    s, _ = _consider_structured(A, best, cost, alg -> _structured_width_cost(alg, b0, K), false, dec)
    s === best || return s, 0, b0
    return best, k, bits
end

# The structured kernels run in plain wrapping Int64/Int128 (no split-word variant).
# Beyond 128 bits the multiset series runs in the multi-modular lanes (K primes; GMP
# only beyond the prime table) and the frontier and tree DPs in BigInt. Both DPs are
# dominated by hashing, so a wider word costs them relatively little.
function _structured_width_cost(alg::Symbol, bits::Int, K::Union{Nothing, Int})
    bits == 64 && return 1.0
    if alg === :frontier || alg === :treewidth
        return bits == 128 ? FRONTIER_INT128_COST : FRONTIER_BIGINT_COST
    end
    return bits == 128 ? INT128_COST : _width_cost(0, false, K)
end

# Method for an accelerator under `:auto`: dense Glynn or the multiset series,
# whichever the Gray-unit cost model prefers (both run in the same residue lanes).
function _backend_choice(A::Matrix)
    m, n = size(A)
    cg = _feasible(:glynn, m, n, false) ? _base_cost(:glynn, m, n, false) : Inf
    return _multiset_cost(A, false) < cg ? :multiset : :glynn
end

# Inverse of an odd integer modulo 2^w by Newton–Hensel iteration x ← x(2 - o x):
# o·o ≡ 1 (mod 8), and each step doubles the number of correct bits (3 → 6 → … → 192).
function _inv_odd(::Type{W}, o::BigInt) where {W <: Base.BitInteger}
    a = o % W
    x = a
    for _ in 1:6
        x *= 2 - a * x
    end
    return x
end

# Exact P from the wrapped S ≡ 2^k·o·P (mod 2^w), given |P| < 2^(w-k-1).
function _exact_quotient(S::W, k::Int, o::Union{Nothing, BigInt}) where {W <: Union{Int64, Int128}}
    x = S >> k                                  # ≡ o·P (mod 2^(w-k))
    o === nothing || (x *= _inv_odd(W, o))      # ≡ P   (mod 2^(w-k))
    return (x << k) >> k                        # sign-extend from w-k bits
end
_exact_quotient(S::BigInt, k::Int, o::Union{Nothing, BigInt}) = o === nothing ? S >> k : div(S >> k, o)
_exact_quotient(S::Complex, k::Int, o::Union{Nothing, BigInt}) =
    complex(_exact_quotient(real(S), k, o), _exact_quotient(imag(S), k, o))

function _run_exact(::Type{W}, A::Matrix, alg::Symbol, k::Int, threads::Bool,
                    plan::StructuredPlan = nothing) where {W}
    Aw = Matrix{W}(undef, size(A))
    @inbounds for idx in eachindex(A, Aw)
        Aw[idx] = _wrap(W, A[idx])
    end
    m, n = size(Aw)
    alg === :naive && return _naive(Aw)
    alg === :multiset && return _run_multiset(Aw, threads)
    alg === :multiset_dp && return _run_multiset_dp(Aw)
    alg === :frontier && return _run_frontier(Aw, threads, plan isa FrontierPlan ? plan : nothing)
    alg === :treewidth && return _run_treewidth(Aw, threads, plan isa TreeDecomposition ? plan : nothing)
    if alg === :glynn
        D, v0, w, nbits = _glynn_parts(Aw)
        o = m == n ? nothing : _glynn_odd_factor(m, n)
        return _exact_quotient(_exact_series(D, v0, w, nbits, A, threads), k,
                               (o === nothing || isone(o)) ? nothing : o)
    end
    D, v0, w, nbits = _ryser_parts(Aw)
    return _ryser_finish(_exact_series(D, v0, w, nbits, A, threads), m, n)
end

_exact_series(D, v0, w, nbits::Int, ::Matrix, threads::Bool) = _gray_sum(D, v0, w, nbits, threads)

function _exact_series(D::Matrix{Int128}, v0::Vector{Int128}, w, nbits::Int,
                       A::Matrix{<:Integer}, threads::Bool)
    order = _lane_layout(A)
    order === nothing && return _gray_sum(D, v0, w, nbits, threads)
    Ds, v0s = _split_parts(D, v0, order)
    return _gray_sum(Ds, v0s, w, nbits, threads)::Int128
end

_fits(::Type{R}, x::Integer) where {R <: Integer} = R === BigInt || typemin(R) <= x <= typemax(R)
_fits(::Type{Complex{R}}, z::Complex) where {R <: Integer} = _fits(R, real(z)) && _fits(R, imag(z))
_fits(::Type{Rational{R}}, q::Rational) where {R <: Integer} = _fits(R, numerator(q)) && _fits(R, denominator(q))
# Floating point has no range error: out-of-range values round to ±Inf or 0.
_fits(::Type{<:Union{AbstractFloat, Complex{<:AbstractFloat}}}, x) = true

function _checked_result(::Type{R}, P) where {R}
    _fits(R, P) || throw(OverflowError(
        "the permanent $P does not fit in $R; compute it in a wider type, e.g. " *
        "permanent(BigInt, A) or permanent(Int128, A)"))
    return convert(R, P)
end

function _permanent_exact(A::Matrix{T}, ::Type{R}, method::Symbol, threads::Bool,
                          backend = nothing) where {T <: Union{Integer, Complex{<:Integer}}, R}
    m, n = size(A)
    lB = _log2_magnitude_bound(A)
    lB == -Inf && return zero(R)
    if backend !== nothing                     # accelerator: multi-modular series
        alg = method === :auto ? _backend_choice(A) : method
        alg === :multiset && return _checked_result(R, _run_backend_multiset(backend, A, lB))
        return _checked_result(R, _run_backend(backend, A, alg, lB))
    end
    method === :dft && return _checked_result(R, _run_dft(A, lB, threads))
    B = exp2(lB)
    K = _mod_prime_count(lB)
    dec = _Decision()
    alg, k, bits = _select_exact(method, A, B, K, dec)
    arith = _exact_arithmetic(alg, bits, K)
    if arith === :int64
        return _checked_result(R, _run_exact(_with_word(T, Int64), A, alg, k, threads, dec.plan))
    elseif arith === :int128
        return _checked_result(R, _run_exact(_with_word(T, Int128), A, alg, k, threads, dec.plan))
    elseif arith === :modular && K !== nothing     # (always true here; narrows K for the compiler)
        alg === :multiset && return _checked_result(R, _run_modular_multiset(A, K, threads))
        return _checked_result(R, _run_modular(A, alg, K, threads))
    else
        return _checked_result(R, _run_exact(_with_word(T, BigInt), A, alg, k, threads, dec.plan))
    end
end

# Arithmetic of the exact CPU pipeline for method `alg` with accumulator width `bits`
# (64, 128, or 0: wide) and `K` primes for the wide tier (`nothing`: beyond the prime
# table): wrapping `:int64` or `:int128`, `:modular` (the dense series and `:multiset`
# in residue lanes), or `:bigint` (the other methods, and everything beyond the table).
function _exact_arithmetic(alg::Symbol, bits::Int, K::Union{Nothing, Int})
    bits == 64 && return :int64
    bits == 128 && return :int128
    K !== nothing && alg in (:ryser, :glynn, :multiset) && return :modular
    return :bigint
end

# --------------------------------------------------------------- rationals
#
# Multilinearity in the rows: per(diag(d)·A) = (Π d_i)·per(A). Scaling row i by the lcm
# d_i of its denominators gives an integer matrix, whose permanent is computed exactly by
# the integer pipeline (machine words when the bound allows) and then divided by Π d_i.

# Row i scaled by the lcm d_i of its denominators: the integer matrix Z and Π d_i.
function _rational_to_integer(A::Matrix{<:Rational})
    m, n = size(A)
    Z = Matrix{BigInt}(undef, m, n)
    dprod = big(1)
    @inbounds for i in 1:m
        d = big(1)
        for j in 1:n
            d = lcm(d, big(denominator(A[i, j])))
        end
        for j in 1:n
            a = A[i, j]
            Z[i, j] = big(numerator(a)) * div(d, big(denominator(a)))
        end
        dprod *= d
    end
    return Z, dprod
end

function _permanent_rational(A::Matrix{Rational{T}}, ::Type{Rational{U}}, method::Symbol,
                             threads::Bool, backend = nothing) where {T, U}
    Z, dprod = _rational_to_integer(A)
    q = _permanent_exact(Z, BigInt, method, threads, backend) // dprod
    if !(_fits(U, numerator(q)) && _fits(U, denominator(q)))
        throw(OverflowError("the permanent $q does not fit in Rational{$U}; compute it " *
                            "in a wider type, e.g. permanent(Rational{BigInt}, A)"))
    end
    return Rational{U}(q)
end

# ------------------------------------------------------------ floating point

"""
    MatrixPermanents.exact_halving(T) -> Bool

Whether `x / 2` is exact in `T` (up to underflow). This enables the Nijenhuis–Wilf form
of Ryser and Glynn's formula, which both divide by powers of two. It is true for binary
floating point, rationals and their complex versions.

Other number types may opt in by adding a method, for example
`MatrixPermanents.exact_halving(::Type{MyType}) = true`. Such a type must also define
`x / d` for an integer `d` (2, or a power of two as a `BigInt`), returning the exact
quotient in `MyType`; a prime field of odd characteristic, for instance, multiplies by
the inverse of `d`. For a rectangular matrix, Glynn's formula also divides by
``(n-m)!``, which can be zero in such a type, so opted-in types use these formulas for
square matrices only, and Ryser's division-free formula for rectangular ones.
"""
exact_halving(::Type) = false
exact_halving(::Type{<:Union{Base.IEEEFloat, BigFloat, Rational}}) = true
exact_halving(::Type{Complex{T}}) where {T <: Real} = exact_halving(T)

# Rectangular Glynn (dense and multiset) divides by (n-m)!, exact only in characteristic
# zero: floating point, rationals and their complex versions.
_exact_factorial_division(::Type) = false
_exact_factorial_division(::Type{<:Union{AbstractFloat, Rational}}) = true
_exact_factorial_division(::Type{Complex{T}}) where {T <: Real} = _exact_factorial_division(T)

# ------------------------------------------------ power-of-two equilibration
#
# Ryser's and Glynn's formulas (and the multiset series) sum over subsets of columns.
# Their rounding error is relative to the largest terms, which are dominated by the
# largest columns, so a matrix whose columns differ in scale loses digits to
# cancellation: with column scales spread over 8 bits, a random 18×18 Float64 permanent
# kept about 5 correct digits; over 30 bits, none. For square A,
# per(D₁·A·D₂) = per(A)·Π D₁·Π D₂, and scaling by powers of two is exact in binary
# floating point (barring underflow of entries far below their row's largest). Row
# scaling alone changes no rounding, so the matrix is left as it is when, after its rows
# are scaled to put their largest |entry| in [1, 2), the largest entries of its columns
# span at most EQUILIBRATE_MIN_SPREAD bits. Otherwise it is balanced (`_balance!`):
# Sinkhorn's iteration in powers of two, which scales the rows and then the columns so
# that each sum of |entries| lies in [1, 2), and repeats until nothing moves. A single
# sweep putting the largest entries in [1, 2) is not enough: when one column is much
# larger than the rest it holds every row's largest entry, the row factors then follow
# that column's entries, and the other columns are left with one or two rows far above
# the others (Glynn's sum of a random 8×8 matrix with columns 2^±40 apart lost up to 6
# digits, permanent_minors up to 13). Balancing removes any diagonal scaling, since
# D₁·A·D₂ and A balance to the same matrix up to the rounding to powers of two. The
# other methods add products that use every column exactly once, so column scales cannot
# cause cancellation there.

_equilibrable(::Type) = false
_equilibrable(::Type{<:AbstractFloat}) = true
_equilibrable(::Type{Complex{T}}) where {T <: AbstractFloat} = true

_absmax(x::Real) = abs(x)
_absmax(z::Complex) = max(abs(real(z)), abs(imag(z)))
_ldexp(x::Real, k::Int) = ldexp(x, k)
_ldexp(z::Complex, k::Int) = complex(ldexp(real(z), k), ldexp(imag(z), k))

# Exponent of |x| (of the larger part for complex x), for nonzero finite x. For Float64
# it is read from the bits: the biased exponent field minus 1023, which is exact for
# normal numbers, -1023 for subnormals (still a valid power of two to scale by), and
# 1024 for Inf and NaN, which `_glynn_small_equilibrated` checks for instead of a
# separate isfinite pass.
_absexp(x) = exponent(_absmax(x))
_absexp(x::Float64) = Int((reinterpret(UInt64, x) >> 52) & 0x7ff) - 1023
_absexp(z::ComplexF64) = max(_absexp(real(z)), _absexp(imag(z)))

# A non-negative permanent is a sum of positive products, but the subset-sum formulas
# subtract terms that can exceed it by many orders of magnitude, even when every row and
# column has entries of the same largest size, as in I + λA with a large λ. `_balance!`
# does not see that: it stops as soon as each sum is within a factor 2 of 1.
#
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
    _near_doubly_stochastic(A) && return A, 0
    s = _nonnegative_support(A, "permanent")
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

# Whether two sweeps of Sinkhorn's iteration bring a non-negative A close to doubly
# stochastic. Once the columns sum to 1, a zero permanent forces Σ (row sum - 1)² ≥ 1/n
# (Linial, Samorodnitsky & Wigderson 2000), so a sum well below that means that the
# permanent is not small, whatever the sizes of single entries, and the ordinary
# equilibration is enough. Overflow or a zero sum gives NaN or Inf, hence `false`.
function _near_doubly_stochastic(A::Matrix{T}) where {T <: Base.IEEEFloat}
    n = size(A, 1)
    r, c = ones(T, n), ones(T, n)               # A[i, j] * c[j] / r[i] is the scaled matrix
    dev = T(Inf)
    @inbounds for sweep in 1:3
        dev = zero(T)
        for i in 1:n
            t = zero(T)
            for j in 1:n
                t += A[i, j] * c[j]
            end
            dev += (t / r[i] - 1)^2             # after two sweeps, the columns sum to 1
            r[i] = t
        end
        sweep == 3 && break
        for j in 1:n
            t = zero(T)
            for i in 1:n
                t += A[i, j] / r[i]
            end
            c[j] = 1 / t
        end
    end
    return dev < 1 / (2n)
end

"""
    _equilibrate(A) -> (B, e)

For a square floating-point `A`: `B = D₁·A·D₂` with power-of-two diagonal scalings that
balance `A` (`_balance!`: every column's sum of |entries| in [1, 2), the rows' close to
it), and `e` with per(A) = 2^e · per(B). Returns `(A, 0)` unchanged when the column
exponents, after scaling each row's largest |entry| into [1, 2), span at most
EQUILIBRATE_MIN_SPREAD bits, where scaling gains nothing, and when an entry is not
finite or a row or column is zero (the methods handle those). Exponents are compared as
integers: exponent(x·2^k) = exponent(x) + k. A real non-negative matrix that is badly scaled
is balanced more closely, by `_balance`.
"""
function _equilibrate(A::Matrix{T}) where {T}
    n = size(A, 1)
    all(isfinite, A) || return A, 0
    B, k = _balance(A)
    B === A || return B, k
    r = Vector{Int}(undef, n)
    @inbounds for i in 1:n
        r[i] = _row_exponent(A, i, n)
        r[i] == typemin(Int) && return A, 0
    end
    c = Vector{Int}(undef, n)
    @inbounds for j in 1:n
        c[j] = _column_exponent(A, j, n, i -> r[i])
        c[j] == typemin(Int) && return A, 0
    end
    maximum(c) - minimum(c) <= EQUILIBRATE_MIN_SPREAD && return A, 0
    _balance!(r, c, A, n) || return A, 0
    return _scaled(A, r, c), sum(r) + sum(c)
end

"""
    _balance!(r, c, A, n) -> Bool

Sinkhorn's iteration in powers of two. On entry, `r` and `c` hold exponents that put the
largest |entry| of each row, then of each column, of 2^-r_i·A·2^-c_j in [1, 2) (so no
entry exceeds 2 and no sum can overflow). Each sweep adds to r_i the exponent of row
i's sum of |entries| (of the larger part, for complex entries), then does the same for
the columns, so that each sum lies in [1, 2); sweeps stop when none moves, or after
EQUILIBRATE_SWEEPS. The columns go last, so every column sum ends in [1, 2). Returns
`false`, leaving `A` to be used as it is, if a sum underflows to zero.
"""
function _balance!(r::AbstractVector{Int}, c::AbstractVector{Int}, A::Matrix, n::Int)
    z = zero(_absmax(A[1, 1]))
    for _ in 1:EQUILIBRATE_SWEEPS
        moved = false
        @inbounds for i in 1:n
            s = z
            for j in 1:n
                s += ldexp(_absmax(A[i, j]), -(r[i] + c[j]))
            end
            iszero(s) && return false
            k = exponent(s)
            k == 0 || (r[i] += k; moved = true)
        end
        @inbounds for j in 1:n
            s = z
            for i in 1:n
                s += ldexp(_absmax(A[i, j]), -(r[i] + c[j]))
            end
            iszero(s) && return false
            k = exponent(s)
            k == 0 || (c[j] += k; moved = true)
        end
        moved || break
    end
    return true
end

# Largest exponent in row i (typemin(Int) for a zero row).
@inline function _row_exponent(A::Matrix, i::Int, n::Int)
    e = typemin(Int)
    @inbounds for j in 1:n
        x = A[i, j]
        iszero(x) || (e = max(e, _absexp(x)))
    end
    return e
end

# Largest exponent in column j after scaling row i by 2^-rexp(i).
@inline function _column_exponent(A::Matrix, j::Int, n::Int, rexp::F) where {F}
    e = typemin(Int)
    @inbounds for i in 1:n
        x = A[i, j]
        iszero(x) || (e = max(e, _absexp(x) - rexp(i)))
    end
    return e
end

function _scaled(A::Matrix, r, c)
    n = size(A, 1)
    B = similar(A)
    @inbounds for j in 1:n, i in 1:n
        B[i, j] = _ldexp(A[i, j], -(r[i] + c[j]))
    end
    return B
end

# The small-matrix Glynn kernel (n ≤ SMALL_GLYNN_MAX_N ≤ 8) on the equilibrated matrix,
# with the same rule as `_equilibrate` but without allocating when nothing is scaled.
function _glynn_small_equilibrated(A::Matrix{<:Union{Float64, ComplexF64}})
    n = size(A, 1)
    B, k = _balance(A)
    B === A || return _ldexp(_glynn_small(B), k)
    r = ntuple(i -> i <= n ? _row_exponent(A, i, n) : 0, Val(8))
    any(e -> e == typemin(Int) || e >= 1024, r) && return _glynn_small(A)   # zero row, Inf/NaN
    lo, hi = typemax(Int), typemin(Int)
    for j in 1:n
        cj = _column_exponent(A, j, n, i -> r[i])
        cj == typemin(Int) && return _glynn_small(A)
        lo, hi = min(lo, cj), max(hi, cj)
    end
    hi - lo <= EQUILIBRATE_MIN_SPREAD && return _glynn_small(A)
    rv = [r[i] for i in 1:n]
    c = [_column_exponent(A, j, n, i -> r[i]) for j in 1:n]
    _balance!(rv, c, A, n) || return _glynn_small(A)
    return _ldexp(_glynn_small(_scaled(A, rv, c)), sum(rv) + sum(c))
end

# Whether the halving formulas (Glynn, Nijenhuis–Wilf, multiset Glynn) may run on an m×n
# matrix of compute type C.
_halving_usable(::Type{C}, m::Int, n::Int) where {C} =
    exact_halving(C) && (m == n || _exact_factorial_division(C))

# Reduced-precision floats are accumulated in Float64 and rounded once at the end.
_compute_type(::Type{T}) where {T} = T
_compute_type(::Type{<:Union{Float16, Float32}}) = Float64
_compute_type(::Type{Complex{T}}) where {T <: Union{Float16, Float32}} = ComplexF64

# (n-m)! in T: a float product (exact up to 22!, rounded once per factor beyond), or exact.
_factorial_in(::Type{T}, k::Int) where {T <: Union{AbstractFloat, Complex{<:AbstractFloat}}} =
    prod(T(i) for i in 1:k; init = one(T))
_factorial_in(::Type{T}, k::Int) where {T} = convert(T, factorial(big(k)))

_pow2_scale(x::AbstractFloat, k::Int) = ldexp(x, -k)
_pow2_scale(z::Complex{<:AbstractFloat}, k::Int) = complex(ldexp(real(z), -k), ldexp(imag(z), -k))
_pow2_scale(x, k::Int) = x / big(2)^k

"""
    _subtractive(T) -> Bool

Whether `T` defines its own `-`. A type that only reaches Julia's generic fallbacks for
`Number` (which throw "not defined"), such as a max-plus semiring, does not; for it `:auto` chooses among the methods that only add products
(`:naive`, `:frontier`, `:treewidth`, `:multiset_dp`), and the methods that subtract
refuse it by name.
"""
_subtractive(::Type{<:Union{Real, Complex}}) = true
function _subtractive(::Type{T}) where {T}
    M = try
        which(-, Tuple{T, T})
    catch
        return false
    end
    # A Number subtype with no `-` of its own reaches the same fallback as this one.
    return M !== which(-, Tuple{_NoSubtraction, _NoSubtraction}) &&
           M !== which(-, Tuple{Number, Number})
end
struct _NoSubtraction <: Number end

# The methods whose formulas subtract (signed sums over subsets or Fourier terms).
const SUBTRACTING = (:ryser, :glynn, :multiset, :dft)

function _select_field(method::Symbol, A::Matrix, halving::Bool, ::Type{T},
                       dec::_Decision = _Decision()) where {T}
    m, n = size(A)
    subtractive = _subtractive(eltype(A))
    if method !== :auto
        if !subtractive && method in SUBTRACTING
            throw(ArgumentError("method = :$method subtracts, and element type $T defines " *
                                "no `-`; use :naive, :frontier, :treewidth or :multiset_dp, " *
                                "or method = :auto"))
        end
        if method === :dft
            throw(ArgumentError("method = :dft is implemented in modular arithmetic, for " *
                                "integer, Gaussian-integer and rational matrices only; " *
                                "element type $T is not supported"))
        end
        if method === :glynn && !halving && exact_halving(_compute_type(T))
            throw(ArgumentError("method = :glynn on a rectangular matrix divides by " *
                                "(n-m)!, which is exact only for floating-point and " *
                                "rational types; element type $T uses method = :ryser"))
        end
        if method === :glynn && !halving
            throw(ArgumentError("method = :glynn divides by 2^(n-1), which is not exact " *
                                "for element type $T; use method = :ryser, or define " *
                                "MatrixPermanents.exact_halving(::Type{$T}) = true"))
        end
        _check_gray_size(method, m, n, halving)
        return method
    end
    best = :naive
    cost = _base_cost(:naive, m, n, halving)
    push!(dec.costs, :naive => cost)
    candidates = !subtractive ? () : halving ? (:glynn, :ryser) : (:ryser,)
    for alg in candidates
        _feasible(alg, m, n, halving) || continue
        c = _base_cost(alg, m, n, halving)
        push!(dec.costs, alg => c)
        if c < cost
            best, cost = alg, c
        end
    end
    dense = cost
    best, cost = _consider_structured(A, best, cost,
                                      alg -> !subtractive && alg === :multiset ? Inf : 1.0,
                                      halving, dec)
    # Floating point (real or complex) with repeated columns or rows: the alternating
    # series (dense or multiset) has a rounding error relative to the sum of its absolute
    # terms, which can exceed the permanent by any factor (per(J_n) in ComplexF64 was
    # 220 % off at n = 100 and NaN at n = 160). The DP adds products of entries, so its
    # error is relative to per(|A|): no larger than the series' in any measured case
    # (signed and complex too), and exact up to rounding for nonnegative A. So the
    # cancellation-free `:multiset_dp` is used whenever its states fit, even where the
    # multiset series would be cheaper (it runs on all threads, the DP on one).
    if dense > STRUCTURE_MIN_COST && _float_entries(A)
        c = _multiset_dp_cost(A)
        push!(dec.costs, :multiset_dp => c)
        c < Inf && (best === :multiset || c < cost) && (best = :multiset_dp)
    elseif dense > STRUCTURE_MIN_COST && !subtractive
        # Without subtraction the multiset series is out, but its cancellation-free DP
        # serves repeated columns.
        c = _multiset_dp_cost(A)
        push!(dec.costs, :multiset_dp => c)
        c < cost && (best = :multiset_dp)
    end
    return best
end

_float_entries(::Matrix{<:Union{AbstractFloat, Complex{<:AbstractFloat}}}) = true
_float_entries(::Matrix) = false

function _run_field(A::Matrix{T}, alg::Symbol, halving::Bool, threads::Bool,
                    plan::StructuredPlan = nothing) where {T}
    m, n = size(A)
    alg === :naive && return _naive(A)
    alg === :multiset && return halving ? _run_multiset_glynn(A, threads) : _run_multiset(A, threads)
    alg === :multiset_dp && return _run_multiset_dp(A)
    alg === :frontier && return _run_frontier(A, threads, plan isa FrontierPlan ? plan : nothing)
    alg === :treewidth && return _run_treewidth(A, threads, plan isa TreeDecomposition ? plan : nothing)
    return _dense_field(A, alg, halving) do D, v0, w, nbits
        _gray_sum(D, v0, w, nbits, threads)
    end
end

# Dense Glynn, Nijenhuis–Wilf or Ryser in a field type. `sumf(D, v0, w, nbits)` sums the
# Gray-code series: on CPU threads (`_run_field`) or on an accelerator
# (`_permanent_backend_float`), with the same formulas and normalisation.
function _dense_field(sumf::F, A::Matrix{T}, alg::Symbol, halving::Bool) where {F, T}
    m, n = size(A)
    if alg === :glynn
        D, v0, w, nbits = _glynn_parts(A)
        S = _pow2_scale(sumf(D, v0, w, nbits), n - 1)
        return m == n ? S : S / _factorial_in(T, n - m)
    end
    if halving && m == n
        D, v0, w, nbits = _nijenhuis_wilf_parts(A)
        return _nijenhuis_wilf_finish(sumf(D, v0, w, nbits), n)
    end
    D, v0, w, nbits = _ryser_parts(A)
    return _ryser_finish(sumf(D, v0, w, nbits), m, n)
end

# Floating point on an accelerator with Float64 support: computed in Float64 (or
# ComplexF64), as on the CPU; `:auto` is dense Glynn (the structured float methods run on
# the CPU only). Block sums come back to the CPU and are added in block order, so the
# result is reproducible for a given matrix size, but not bitwise equal to the CPU path,
# whose blocks differ.
function _permanent_backend_float(A::Matrix{T}, ::Type{R}, method::Symbol, backend) where {T, R}
    m, n = size(A)
    C = _compute_type(T)
    Ac = C === T ? A : convert(Matrix{C}, A)
    alg = method === :auto ? :glynn : method
    _check_gray_size(alg, m, n, true)
    B, e = m == n ? _equilibrate(Ac) : (Ac, 0)
    S = _dense_field(B, alg, true) do D, v0, w, nbits
        _float_sum_backend(backend, D, v0, w, nbits)
    end
    return convert(R, _ldexp(S, e))
end

"""
    _float_sum_backend(backend, D, v0, w, nbits) -> S

The floating-point Gray-code series of `_gray_sum`, computed on `backend`. Implemented by
the KernelAbstractions extension; this fallback explains how to load it.
"""
function _float_sum_backend(backend, D, v0, w, nbits)
    throw(ArgumentError("backend = $(repr(backend)) needs the KernelAbstractions extension: " *
                        "load KernelAbstractions.jl and a GPU package first (e.g. `using CUDA` " *
                        "and pass `backend = CUDABackend()`)"))
end

# Whether `backend` computes in Float64. The extension asks KernelAbstractions
# (`supports_float64`: false for Metal); without it, `_float_sum_backend` explains.
_backend_float64(backend) = true

function _permanent_field(A::Matrix{T}, ::Type{R}, method::Symbol, threads::Bool) where {T, R}
    m, n = size(A)
    C = _compute_type(T)
    if (method === :auto || method === :glynn) && m == n &&
       SMALL_GLYNN_MIN_N <= n <= SMALL_GLYNN_MAX_N && C <: Union{Float64, ComplexF64}
        return convert(R, _glynn_small_equilibrated(C === T ? A : convert(Matrix{C}, A)))
    end
    S, e = _field_parts(A, method, threads, false)
    return convert(R, iszero(e) ? S : _ldexp(S, e))
end

# The permanent of a field matrix as `(S, e)` with per(A) = S·2^e, S in the compute
# type. With `ranged`, the rows are also scaled by powers of two (`_range_scale`) so
# that no partial sum can overflow, whatever per(A) is; `logpermanent` uses this.
function _field_parts(A::Matrix{T}, method::Symbol, threads::Bool, ranged::Bool) where {T}
    m, n = size(A)
    C = _compute_type(T)
    halving = _halving_usable(C, m, n)
    Ac = C === T ? A : convert(Matrix{C}, A)
    dec = _Decision()
    alg = _select_field(method, Ac, halving, T, dec)
    B, e = m == n && _equilibrable(C) && alg in (:glynn, :ryser, :multiset) ? _equilibrate(Ac) : (Ac, 0)
    if ranged && _equilibrable(C)
        B, k = _range_scale(B)
        e += k
    end
    return _run_field(B, alg, halving, threads, dec.plan), e
end

# Rows scaled by powers of two, `(B, k)` with per(A) = 2^k·per(B), so that each row's
# sum of absolute values lies in [2^(h-1), 2^h) with h ≈ RANGE_HEADROOM_BITS / m. Every
# Gray-code term, and every partial sum of the methods that add products (a sum over
# some rows of products of entries), is then at most 2^(h·m) ≤ 2^RANGE_HEADROOM_BITS
# times the number of terms, far from overflow. Scaling a row by a power of two scales
# every term of every method exactly, so the digits of the result do not change. A
# zero row, or one with an entry that is not finite, is left as it is.
function _range_scale(A::Matrix{T}) where {T}
    m, n = size(A)
    # Rectangular Glynn weights its terms by (n - 2c)^(n-m) ≤ n^(n-m) before dividing
    # by (n-m)!: keep that much more room (the Gray methods have n ≤ 64).
    h = fld(RANGE_HEADROOM_BITS - (n <= 64 ? ceil(Int, (n - m) * log2(n)) : 0), m)
    t = zeros(Int, m)
    @inbounds for i in 1:m
        emax = typemin(Int)
        finite = true
        for j in 1:n
            x = A[i, j]
            isfinite(x) || (finite = false)
            iszero(x) || (emax = max(emax, exponent(_absmax(x))))
        end
        (finite && emax != typemin(Int)) || continue
        s = zero(real(T))
        for j in 1:n
            s += abs(_ldexp(A[i, j], -emax))         # ≤ √2·2 per entry: no overflow
        end
        t[i] = emax + exponent(s) + 1 - h            # row sum · 2^-t[i] ∈ [2^(h-1), 2^h)
    end
    all(iszero, t) && return A, 0
    B = similar(A)
    @inbounds for j in 1:n, i in 1:m
        B[i, j] = _ldexp(A[i, j], -t[i])
    end
    return B, sum(t)
end

"""
    _glynn_small(A::Matrix) -> eltype(A)

Glynn's formula for a small square floating-point matrix, in one pass over the Gray
code with a single allocation (the row sums). For `n ≤ SMALL_GLYNN_MAX_N` the setup of
the general kernel (`_glynn_parts`, block partition) costs more than the series itself,
which matters to callers that compute many small permanents, such as boson-sampling
codes. Same formula and the same `2^(n-1)` normalisation as the general kernel:

```math
\\operatorname{per} A = 2^{-(n-1)} \\sum_{δ ∈ \\{±1\\}^n,\\ δ_1 = 1}
\\Bigl(\\prod_k δ_k\\Bigr) \\prod_{i=1}^n \\sum_{j=1}^n δ_j a_{ij}.
```
"""
function _glynn_small(A::Matrix{T}) where {T}
    n = size(A, 1)
    v = Vector{T}(undef, n)                    # row sums for δ = (1, …, 1)
    @inbounds for i in 1:n
        s = zero(T)
        for j in 1:n
            s += A[i, j]
        end
        v[i] = s
    end
    p = prod(v)
    g = 0                                      # Gray code of (δ_2, …, δ_n); bit set: δ = -1
    positive = true
    @inbounds for k in 1:((1 << (n - 1)) - 1)
        b = trailing_zeros(k)
        g ⊻= 1 << b
        j = b + 2
        if (g >> b) & 1 == 1
            for i in 1:n
                v[i] -= 2 * A[i, j]
            end
        else
            for i in 1:n
                v[i] += 2 * A[i, j]
            end
        end
        positive = !positive                   # Π δ_k changes sign at every step
        t = v[1]
        for i in 2:n
            t *= v[i]
        end
        p = positive ? p + t : p - t
    end
    return _pow2_scale(p, n - 1)
end

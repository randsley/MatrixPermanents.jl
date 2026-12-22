# All permanental minors D[i, j] = per(A without row i and column j) of a square matrix.
#
# Per is multilinear in the entries, so D[i, j] = ∂per(A)/∂a_ij, and differentiating
# Ryser's formula per(A) = (-1)ⁿ Σ_S (-1)^|S| Π_k r_k(S), r_k(S) = Σ_{j∈S} a_kj, gives
#
#     D[i, j] = (-1)ⁿ Σ_{S ∋ j} (-1)^|S| Π_{k≠i} r_k(S).
#
# Glynn's formula per(A) = 2^-(n-1) Σ_δ (Π δ) Π_k (Σ_j δ_j a_kj), δ ∈ {±1}ⁿ, δ₁ = 1, is
# a polynomial identity too, so likewise
#
#     D[i, j] = 2^-(n-1) Σ_δ (Π δ) δ_j Π_{k≠i} (Σ_l δ_l a_kl).
#
# For each subset (each δ) the n products Π_{k≠i} are formed with prefix and suffix
# products, without division, so the kernels work in any commutative ring and with zero
# row sums. Adding them to the columns costs O(n) per column: O(n²·2ⁿ) in all. Floating
# point uses Glynn's form (half the terms, and the accuracy of `:glynn`); exact types use
# Ryser's, which has no division, in wrapping machine words or modulo word primes.
#
# Block structure. For A = [B X; 0 C] (rows and columns permuted, B and C square), a
# perfect matching of A without row i and column j:
#   • i, j in B: matches B minus (i, j) and all of C:      D_B[i, j] · per(C);
#   • i, j in C:                                          per(B) · D_C[i, j];
#   • i in B, j in C: the rows of C (|C| of them) only have entries in the |C| - 1
#     remaining columns of C:                             0;
#   • i in C, j in B: the rows of C minus i fill the columns of C but one, l, which is
#     taken by some row k of B through X[k, l], and B minus k fills B's columns minus j:
#                    Σ_{k, l} D_B[k, j] X[k, l] D_C[i, l] = (D_C · Xᵀ · D_B)[i, j].
# The fine Dulmage–Mendelsohn blocks of a matrix with a perfect matching, in an order
# where every entry outside them lies in a row of an earlier block and a column of a
# later one, give this form, and C is block triangular in turn. So the minors of A
# follow from each block's minors and permanent, prepending one block at a time.

"""
    permanent_minors(A::AbstractMatrix; threads = true) -> Matrix
    permanent_minors(::Type{T}, A::AbstractMatrix; threads = true) -> Matrix

All permanental minors of the square matrix `A`: the matrix `D` with
`D[i, j] = permanent(A without row i and column j)`.

Since the permanent is linear in each entry, `D[i, j]` is also the derivative of
`permanent(A)` with respect to `A[i, j]`, and the Laplace expansion holds along every
row and column: `sum(A[i, j] * D[i, j] for j in 1:n) == permanent(A)` for each `i`
(exactly, in exact arithmetic).

The result has the element type of `permanent(A)`: exact for integers, Gaussian
integers and rationals, with an `OverflowError` when a minor does not fit (use
`permanent_minors(BigInt, A)` then). `permanent_minors(T, A)` converts the entries to
`T` first. A 0×0 matrix gives a 0×0 result, and a 1×1 matrix `[1]`.

# Method

* One pass over the subsets of columns computes all `n²` minors, in `O(n²·2ⁿ)`
  operations: the derivative of Glynn's formula for floating point, and of Ryser's
  formula for exact types, in wrapping `Int64` or `Int128` words when an a priori bound
  allows, otherwise modulo word-size primes with Chinese remaindering.
* Matrices with zero entries are split into their fine Dulmage–Mendelsohn blocks, as
  in [`permanent`](@ref). The exponential pass then runs on each block only, and the
  minors of the whole matrix follow from the blocks' minors and permanents by matrix
  products, in `O(n³)`. A matrix whose largest matching misses one row has only the
  minors that remove that kind of row nonzero, each computed by `permanent`; if it
  misses two or more rows, every minor is zero.
* Floating-point blocks are scaled by powers of two first, as `permanent` does.
* With `threads = true` the subsets are summed in parallel, in blocks with a fixed
  order of summation: the result does not depend on the number of threads.

A fully indecomposable block of more than 62 rows is refused, since its cost is
proportional to `2ⁿ`.

# Examples
```jldoctest
julia> permanent_minors([1 2; 3 4])
2×2 Matrix{Int64}:
 4  3
 2  1

julia> A = [1 2 3; 4 5 6; 7 8 10];

julia> D = permanent_minors(A);

julia> D[2, 3] == permanent(A[[1, 3], [1, 2]])
true

julia> [sum(A[i, :] .* D[i, :]) for i in 1:3] == fill(permanent(A), 3)
true

julia> permanent_minors([1 0 0; 0 0 0; 0 0 1])     # row 2 is zero
3×3 Matrix{Int64}:
 0  0  0
 0  1  0
 0  0  0

julia> permanent_minors([1//2 1//3; 1//5 1//7])
2×2 Matrix{Rational{Int64}}:
 1//7  1//5
 1//3  1//2
```
"""
function permanent_minors(A::AbstractMatrix; threads::Bool = true)
    m, n = size(A)
    m == n || throw(ArgumentError(
        "permanent_minors requires a square matrix; got $m×$n. For one minor of a " *
        "rectangular matrix use permanent(A[rows, cols])"))
    B = _dense_wide(A)
    return _minors(B, threads)
end

permanent_minors(::Type{T}, A::AbstractMatrix; kwargs...) where {T <: Number} =
    permanent_minors(_convert_entries(T, A); kwargs...)

function _minors(A::Matrix{T}, threads::Bool) where {T <: Number}
    R = _result_type(T)
    n = size(A, 1)
    n == 0 && return Matrix{R}(undef, 0, 0)
    n == 1 && return fill(one(R), 1, 1)
    s = _minor_structure(A)
    s.kind === :zero && return zeros(R, n, n)
    s.kind === :deficient && return _minors_deficient(A, R, s.rows, s.cols, threads)
    return _minors_blocks(A, R, s.blocks, threads)
end

# ------------------------------------------------------------------ structure

# `:blocks` with the diagonal blocks (rows, cols) in triangular order (one block for a
# matrix without zeros or a fully indecomposable one); `:deficient` when a maximum
# matching misses one row, with the rows and columns that some maximum matching misses;
# `:zero` when it misses two or more.
function _minor_structure(A::Matrix)
    n = size(A, 1)
    whole = [(collect(1:n), collect(1:n))]
    any(iszero, A) || return (kind = :blocks, blocks = whole, rows = Int[], cols = Int[])
    ptr, col = _support_rows(A)
    rowmate, colmate = _hopcroft_karp(ptr, col, n)
    free = count(iszero, rowmate)
    free >= 2 && return (kind = :zero, blocks = whole, rows = Int[], cols = Int[])
    if free == 1
        # Rows missed by some maximum matching: those reached from the free row by
        # alternating paths (Berge); likewise for columns, in the transpose.
        rows, _ = _hall_witness(ptr, col, colmate, _first_zero(rowmate), n)
        ptrt, colt = _support_rows(permutedims(A))
        cols, _ = _hall_witness(ptrt, colt, rowmate, _first_zero(colmate), n)
        return (kind = :deficient, blocks = whole, rows = rows, cols = cols)
    end
    dm = _fine_decomposition(A)
    return (kind = :blocks, blocks = _triangular_order(A, dm.blocks), rows = Int[], cols = Int[])
end

function _first_zero(v::Vector{Int})
    for (k, x) in enumerate(v)
        x == 0 && return k
    end
    return 0
end

# The blocks ordered so that every nonzero outside them has its row in an earlier block
# than its column (a topological order of the condensation, which is acyclic; ties go to
# the block listed first, so the order is deterministic).
function _triangular_order(A::Matrix, blocks::Vector{Tuple{Vector{Int}, Vector{Int}}})
    nb = length(blocks)
    nb == 1 && return blocks
    n = size(A, 1)
    colblock = Vector{Int}(undef, n)
    for (b, (_, c)) in enumerate(blocks), j in c
        colblock[j] = b
    end
    succ = [Int[] for _ in 1:nb]
    indeg = zeros(Int, nb)
    seen = zeros(Int, nb)
    for (b, (r, _)) in enumerate(blocks)
        for i in r, j in 1:n
            iszero(A[i, j]) && continue
            t = colblock[j]
            (t == b || seen[t] == b) && continue
            seen[t] = b
            push!(succ[b], t)
            indeg[t] += 1
        end
    end
    order = Int[]
    ready = [b for b in 1:nb if indeg[b] == 0]
    while !isempty(ready)
        b = popfirst!(ready)
        push!(order, b)
        for t in succ[b]
            indeg[t] -= 1
            if indeg[t] == 0
                k = searchsortedfirst(ready, t)
                insert!(ready, k, t)
            end
        end
    end
    return blocks[order]
end

# A maximum matching misses one row: per(A without i, j) is nonzero only if a perfect
# matching of the rest exists, i.e. row i and column j are both missed by some maximum
# matching. Those minors are computed one by one.
function _minors_deficient(A::Matrix, ::Type{R}, rows::Vector{Int}, cols::Vector{Int},
                           threads::Bool) where {R}
    n = size(A, 1)
    D = zeros(R, n, n)
    W = _wide_result(R)
    for j in cols, i in rows
        rr = [k for k in 1:n if k != i]
        cc = [l for l in 1:n if l != j]
        D[i, j] = _checked_minor(R, _permanent(A[rr, cc], :auto, threads, W), i, j)
    end
    return D
end

function _checked_minor(::Type{R}, x, i::Int, j::Int) where {R}
    W = typeof(x)
    W === R && return x
    _fits(R, x) || throw(OverflowError(
        "the minor D[$i, $j] = $x does not fit in $R; compute the minors in a wider " *
        "type, e.g. permanent_minors(BigInt, A)"))
    return convert(R, x)
end

# ------------------------------------------------------------------ rings

# The arithmetic of a kernel run: plain (`+`, `-`, `*` of the element type, wrapping for
# machine integers) or modulo a word prime p < 2^31 on residues in [0, p).
struct _PlainRing end
struct _ModRing
    p::Int64
end

@inline _radd(::_PlainRing, a, b) = a + b
@inline _rsub(::_PlainRing, a, b) = a - b
@inline _rmul(::_PlainRing, a, b) = a * b
@inline _radd(r::_ModRing, a::Int64, b::Int64) = (s = a + b; s >= r.p ? s - r.p : s)
@inline _rsub(r::_ModRing, a::Int64, b::Int64) = (d = a - b; d < 0 ? d + r.p : d)
@inline _rmul(r::_ModRing, a::Int64, b::Int64) = (a * b) % r.p

# Plain arithmetic in machine floats that records whether a product overflowed or
# underflowed (`_minors_float`).
mutable struct _WatchedRing
    lost::Bool
end
@inline _radd(::_WatchedRing, a, b) = a + b
@inline _rsub(::_WatchedRing, a, b) = a - b
@inline _rmul(r::_WatchedRing, a, b) = _watch(r, a * b, iszero(a) || iszero(b))

# `x`, noting a lost value: out of range, unless it is a true zero.
@inline _watch(::_PlainRing, x, ::Bool) = x
@inline function _watch(r::_WatchedRing, x, truezero::Bool)
    truezero || _in_range(x) || (r.lost = true)
    return x
end

# ------------------------------------------------------------------ kernels

# P[i] = Π_{k≠i} v[k], by prefix and suffix products.
@inline function _products_except!(P::Vector{T}, v::Vector{T}, ring) where {T}
    n = length(v)
    p = one(T)
    @inbounds for i in 1:n
        P[i] = p
        p = _rmul(ring, p, v[i])
    end
    s = one(T)
    @inbounds for i in n:-1:1
        P[i] = _rmul(ring, P[i], s)
        s = _rmul(ring, s, v[i])
    end
    return P
end

# acc[:, j] ± P
@inline function _add_column!(acc::Matrix{T}, P::Vector{T}, j::Int, neg::Bool, ring) where {T}
    if neg
        @inbounds @simd for i in eachindex(P)
            acc[i, j] = _rsub(ring, acc[i, j], P[i])
        end
    else
        @inbounds @simd for i in eachindex(P)
            acc[i, j] = _radd(ring, acc[i, j], P[i])
        end
    end
    return acc
end

# Ryser terms with Gray-code index lo ≤ k < hi (subsets of all n columns) added to acc:
# acc[i, j] += (-1)^|S| Π_{k≠i} r_k(S) for j ∈ S. v and P are scratch vectors.
function _ryser_minors_block!(acc::Matrix{T}, A::Matrix{T}, ring, lo::Int, hi::Int,
                              v::Vector{T}, P::Vector{T}) where {T}
    n = size(A, 1)
    fill!(v, zero(T))
    g = lo ⊻ (lo >> 1)
    x = g
    while x != 0
        j = trailing_zeros(x) + 1
        @inbounds for i in 1:n
            v[i] = _radd(ring, v[i], A[i, j])
        end
        x &= x - 1
    end
    for k in lo:(hi - 1)
        if k > lo
            b = trailing_zeros(k)
            g ⊻= 1 << b
            if (g >> b) & 1 == 1
                @inbounds for i in 1:n
                    v[i] = _radd(ring, v[i], A[i, b + 1])
                end
            else
                @inbounds for i in 1:n
                    v[i] = _rsub(ring, v[i], A[i, b + 1])
                end
            end
        end
        g == 0 && continue
        _products_except!(P, v, ring)
        neg = isodd(count_ones(g))
        x = g
        while x != 0
            _add_column!(acc, P, trailing_zeros(x) + 1, neg, ring)
            x &= x - 1
        end
    end
    return acc
end

# Glynn terms with Gray-code index lo ≤ k < hi: bit b of the code set means δ_{b+2} = -1.
# acc[i, j] += (Π δ) δ_j Π_{k≠i} (Σ_l δ_l a_kl).
function _glynn_minors_block!(acc::Matrix{T}, A::Matrix{T}, lo::Int, hi::Int,
                              v::Vector{T}, P::Vector{T}) where {T}
    n = size(A, 1)
    ring = _PlainRing()
    g = lo ⊻ (lo >> 1)
    @inbounds for i in 1:n
        s = zero(T)
        for j in 1:n
            s += (j >= 2 && (g >> (j - 2)) & 1 == 1) ? -A[i, j] : A[i, j]
        end
        v[i] = s
    end
    for k in lo:(hi - 1)
        if k > lo
            b = trailing_zeros(k)
            g ⊻= 1 << b
            if (g >> b) & 1 == 1                  # δ_{b+2}: +1 → -1
                @inbounds for i in 1:n
                    v[i] -= 2 * A[i, b + 2]
                end
            else
                @inbounds for i in 1:n
                    v[i] += 2 * A[i, b + 2]
                end
            end
        end
        _products_except!(P, v, ring)
        c = isodd(count_ones(g))                  # Π δ = -1
        _add_column!(acc, P, 1, c, ring)
        for j in 2:n
            _add_column!(acc, P, j, c ⊻ ((g >> (j - 2)) & 1 == 1), ring)
        end
    end
    return acc
end

# The whole series in blocks of Gray-code indices with fixed boundaries (`_nblocks`),
# each with its own accumulator, added in block order: the same result on any number of
# threads.
function _minors_series(A::Matrix{T}, ring, glynn::Bool, threads::Bool) where {T}
    n = size(A, 1)
    nbits = glynn ? n - 1 : n
    nb = _nblocks(nbits)
    len = (1 << nbits) ÷ nb
    parts = Vector{Matrix{T}}(undef, nb)
    work(b) = begin
        acc = zeros(T, n, n)
        v = Vector{T}(undef, n)
        P = Vector{T}(undef, n)
        lo, hi = (b - 1) * len, b * len
        if glynn
            _glynn_minors_block!(acc, A, lo, hi, v, P)
        else
            _ryser_minors_block!(acc, A, ring, lo, hi, v, P)
        end
        parts[b] = acc
    end
    ntasks = threads ? min(Threads.nthreads(), nb) : 1
    if ntasks == 1
        foreach(work, 1:nb)
    else
        tasks = [Threads.@spawn(foreach(work, t:ntasks:nb)) for t in 1:ntasks]
        foreach(wait, tasks)
    end
    S = parts[1]
    for b in 2:nb, k in eachindex(S)
        S[k] = _radd(ring, S[k], parts[b][k])
    end
    return S
end

# Minors (unnormalised and exact) of a block in a ring, without the sign: Ryser's sum
# times (-1)ⁿ.
function _ryser_minors(A::Matrix{T}, ring, threads::Bool) where {T}
    S = _minors_series(A, ring, false, threads)
    if isodd(size(A, 1))
        for k in eachindex(S)
            S[k] = _rsub(ring, zero(T), S[k])
        end
    end
    return S
end

# Minors of a floating-point (or other exact-halving) block: Glynn's sum on the matrix
# balanced by powers of two (`_balance!`), B = 2^-r_i A 2^-c_j, then
# D_A[i, j] = 2^(Σr - r_i + Σc - c_j) · D_B[i, j], with Glynn's 2^-(n-1) folded into the
# same exponent. The result has element type W, which may have a wider exponent range
# than T; `ring` notes values lost in the final scaling.
function _glynn_minors(A::Matrix{T}, threads::Bool, ring = _PlainRing(), ::Type{W} = T) where {T, W}
    n = size(A, 1)
    if _equilibrable(T) && all(isfinite, A)
        r = [_row_exponent(A, i, n) for i in 1:n]
        if all(!=(typemin(Int)), r)
            c = [_column_exponent(A, j, n, i -> r[i]) for j in 1:n]
            if all(!=(typemin(Int)), c) && _balance!(r, c, A, n)
                S = _minors_series(_scaled(A, r, c), _PlainRing(), true, threads)
                e = sum(r) + sum(c) - (n - 1)
                D = W === T ? S : convert(Matrix{W}, S)
                @inbounds for j in 1:n, i in 1:n
                    D[i, j] = _watch(ring, _ldexp(D[i, j], e - r[i] - c[j]), iszero(D[i, j]))
                end
                return D
            end
        end
    end
    S = _minors_series(A, _PlainRing(), true, threads)
    h = T(2)^(n - 1)
    @inbounds for k in eachindex(S)
        S[k] = S[k] / h
    end
    return W === T ? S : convert(Matrix{W}, S)
end

# ------------------------------------------------------------------ block assembly

# All minors of A (blocks in triangular order) with entries in `ring`, from a kernel
# `minors(Ablock)` giving a block's minors. A block's permanent is the Laplace expansion
# along its first row. The result is assembled in the permuted order (blocks along the
# diagonal) and then put back in A's order.
function _assemble_minors(A::Matrix{T}, blocks, ring, minors::F) where {T, F}
    n = size(A, 1)
    rorder = reduce(vcat, first.(blocks))
    corder = reduce(vcat, last.(blocks))
    G = zeros(T, n, n)
    perC = one(T)
    e = n
    for b in length(blocks):-1:1
        r, c = blocks[b]
        nB = length(r)
        s = e - nB + 1
        if nB == 1
            DB = fill(one(T), 1, 1)
            perB = A[r[1], c[1]]
        else
            DB = minors(A[r, c])::Matrix{T}
            perB = zero(T)
            for j in 1:nB
                perB = _radd(ring, perB, _rmul(ring, A[r[1], c[j]], DB[1, j]))
            end
        end
        if e < n
            C = (e + 1):n
            # Y = Xᵀ·D_B with X = A[r, corder[C]], then G[C, s:e] = G[C, C]·Y.
            nC = length(C)
            Y = zeros(T, nC, nB)
            used = falses(nC)
            for (l, gl) in enumerate(C), k in 1:nB
                x = A[r[k], corder[gl]]
                iszero(x) && continue
                used[l] = true
                for j in 1:nB
                    Y[l, j] = _radd(ring, Y[l, j], _rmul(ring, x, DB[k, j]))
                end
            end
            for j in 1:nB, (l, gl) in enumerate(C)
                used[l] || continue
                y = Y[l, j]
                iszero(y) && continue
                for gi in C
                    G[gi, s + j - 1] = _radd(ring, G[gi, s + j - 1], _rmul(ring, G[gi, gl], y))
                end
            end
            for gj in C, gi in C
                G[gi, gj] = _rmul(ring, G[gi, gj], perB)
            end
        end
        for j in 1:nB, i in 1:nB
            G[s + i - 1, s + j - 1] = _rmul(ring, DB[i, j], perC)
        end
        perC = _rmul(ring, perC, perB)
        e = s - 1
    end
    D = similar(G)
    for j in 1:n, i in 1:n
        D[rorder[i], corder[j]] = G[i, j]
    end
    return D
end

function _check_minor_blocks(blocks)
    for (r, _) in blocks
        length(r) > MAX_GRAY_BITS && throw(ArgumentError(
            "permanent_minors is limited to fully indecomposable blocks of at most " *
            "$(MAX_GRAY_BITS) rows (got one of $(length(r))); its cost is proportional " *
            "to 2^n for each block. For a single minor use permanent(A[rows, cols])"))
    end
    return nothing
end

# ------------------------------------------------------------------ pipelines

function _minors_blocks(A::Matrix{T}, ::Type{R}, blocks, threads::Bool) where {T, R}
    _check_minor_blocks(blocks)
    return _minors_typed(A, R, blocks, threads)
end

# Floating point and other rings. Float16/Float32 are computed in Float64 throughout,
# products across blocks included, and rounded once.
function _minors_typed(A::Matrix{T}, ::Type{R}, blocks, threads::Bool) where {T, R}
    C = _compute_type(T)
    C === T || return convert(Matrix{R}, _minors_typed(convert(Matrix{C}, A), C, blocks, threads))
    T <: Union{Float64, ComplexF64} && return convert(Matrix{R}, _minors_float(A, blocks, threads))
    D = exact_halving(T) ? _assemble_minors(A, blocks, _PlainRing(), B -> _glynn_minors(B, threads)) :
                           _ring_minors(A, blocks, _PlainRing(), threads)
    return convert(Matrix{R}, D)
end

# Machine floats: assembled in T; if a product across blocks (or a block's minor) left the
# range of T, assembled again in BigFloat, whose exponent range is practically unlimited,
# from the same kernels in T, and rounded once.
function _minors_float(A::Matrix{T}, blocks, threads::Bool) where {T}
    ring = _WatchedRing(false)
    D = _assemble_minors(A, blocks, ring, B -> _glynn_minors(B, threads, ring))
    (ring.lost && all(isfinite, A)) || return D
    W = _big_type(T)
    Db = _assemble_minors(convert(Matrix{W}, A), blocks, _PlainRing(),
                          B -> _glynn_minors(convert(Matrix{T}, B), threads, _PlainRing(), eltype(B)))
    return convert(Matrix{T}, Db)
end

# Integers and Gaussian integers: wrapping words when the bound on every minor allows,
# else word primes and Chinese remaindering (or BigInt beyond the prime table).
function _minors_typed(A::Matrix{T}, ::Type{R}, blocks,
                       threads::Bool) where {T <: Union{Integer, Complex{<:Integer}}, R}
    lB = _log2_minor_bound(A)
    bits = _required_width(exp2(lB), 0)
    bits == 64 && return _minors_word(A, R, _with_word(T, Int64), blocks, threads)
    bits == 128 && return _minors_word(A, R, _with_word(T, Int128), blocks, threads)
    K = _mod_prime_count(lB, 1)
    K === nothing && return _minors_word(A, R, _with_word(T, BigInt), blocks, threads)
    n = size(A, 1)
    L = _mod_lanes(K, T <: Complex)
    nl = length(L)
    res = Array{Int64, 3}(undef, nl, n, n)
    for k in 1:nl
        Ak = Int64[_residue(x, L, k) for x in A]
        @views res[k, :, :] .= _ring_minors(Ak, blocks, _ModRing(Int64(L.p[k])), threads)
    end
    return [_checked_minor(R, _mod_combine(res[:, i, j], L, T), i, j) for i in 1:n, j in 1:n]
end

# Wrapping arithmetic in W (exact modulo 2^w; the bound makes the result exact).
function _minors_word(A::Matrix, ::Type{R}, ::Type{W}, blocks, threads::Bool) where {R, W}
    n = size(A, 1)
    Dw = _ring_minors(W[_wrap(W, x) for x in A], blocks, _PlainRing(), threads)
    return [_checked_minor(R, Dw[i, j], i, j) for i in 1:n, j in 1:n]
end

_ring_minors(A::Matrix, blocks, ring, threads::Bool) =
    _assemble_minors(A, blocks, ring, B -> _ryser_minors(B, ring, threads))

# Rationals: row i scaled by the lcm d_i of its denominators gives an integer matrix Z,
# and D_A[i, j] = D_Z[i, j] / Π_{k≠i} d_k.
function _minors_typed(A::Matrix{<:Rational}, ::Type{Rational{U}}, blocks,
                       threads::Bool) where {U}
    n = size(A, 1)
    Z, _ = _rational_to_integer(A)
    d = [foldl(lcm, (big(denominator(A[i, j])) for j in 1:n); init = big(1)) for i in 1:n]
    DZ = _minors_typed(Z, BigInt, blocks, threads)
    dprod = prod(d)
    out = Matrix{Rational{U}}(undef, n, n)
    for j in 1:n, i in 1:n
        q = DZ[i, j] // div(dprod, d[i])
        out[i, j] = _checked_minor(Rational{U}, q, i, j)
    end
    return out
end

# log₂ of a bound on every |minor|: per(|A| without i, j) is at most the product of the
# other rows' absolute sums, and of the other columns'. Each product is the total minus
# the smallest line (or, with one zero line, the other lines). Rounding margin as in
# `_log2_magnitude_bound`.
function _log2_minor_bound(A::Matrix)
    n = size(A, 1)
    return min(_log2_lines_but_one(A, n, false), _log2_lines_but_one(A, n, true)) + 2e-6
end

function _log2_lines_but_one(A::Matrix, n::Int, cols::Bool)
    total = 0.0
    smallest = Inf
    zero_lines = 0
    @inbounds for l in 1:n
        r = 0.0
        lmax = -Inf
        for t in 1:n
            x = cols ? A[t, l] : A[l, t]
            iszero(x) && continue
            r += _absf(x)
            lmax = max(lmax, _log2abs(x))
        end
        if lmax == -Inf
            zero_lines += 1
            continue
        end
        lr = isfinite(r) ? log2(r) : lmax + log2(n)
        total += lr
        smallest = min(smallest, lr)
    end
    zero_lines >= 2 && return -Inf
    zero_lines == 1 && return total
    return total - smallest
end

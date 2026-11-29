# Gray-code engine shared by Ryser's and Glynn's formulas.
#
# Every exponential-time method in this package reduces to one sum
#
#     S = Σ_{k=0}^{2^b - 1} w(c_k) · Π_{i=1}^{m} v_i(g_k),
#
#     g_k = k ⊻ (k >> 1)                  (binary reflected Gray code),
#     c_k = popcount(g_k),
#     v(g) = v⁰ + Σ_{j : bit j-1 of g set} D[:, j],
#
# for a start vector v⁰ ∈ Tᵐ, a column-update matrix D ∈ T^{m×b} and a weight w that
# depends only on the popcount. Consecutive Gray codes differ in exactly one bit
# (bit `trailing_zeros(k)` of g_{k-1}), so each step costs one column update plus one
# m-fold product: O(m) work per term and no allocation.

"""
    AlternatingWeights()

Popcount weight `w(c) = (-1)^c`. Used by square Ryser, Nijenhuis–Wilf and Glynn, where it
is applied by a branch (add or subtract) rather than a multiplication.
"""
struct AlternatingWeights end

"""
    TableWeights(table)

Popcount weight `w(c) = table[c + 1]`. Used by the rectangular formulas. A zero entry
means that terms with that popcount vanish, and their products are skipped.
"""
struct TableWeights{T}
    table::Vector{T}
end

@inline _needs_product(::AlternatingWeights, c::Int) = true
@inline _needs_product(w::TableWeights, c::Int) = !iszero(@inbounds w.table[c + 1])

@inline _accumulate(acc, ::AlternatingWeights, c::Int, p) = isodd(c) ? acc - p : acc + p
@inline _accumulate(acc, w::TableWeights, c::Int, p) = muladd(@inbounds(w.table[c + 1]), p, acc)

# v .= op.(v, D[:, j]), returning Π_i v_i. Fused so v is traversed once per Gray step.
#
# IEEE floats: `@simd` lets LLVM vectorise the product reduction. Everything else
# (complex numbers, Int64/Int128, whose multiplies have no vector form on common
# hardware): four independent partial products break the dependency chain of the
# m-fold product, so the multiplier pipeline stays full.
@inline function _update_product!(op::F, v::Vector{T}, D::Matrix{T}, j::Int) where {F, T <: Base.IEEEFloat}
    p = one(T)
    @inbounds @simd for i in eachindex(v)
        x = op(v[i], D[i, j])
        v[i] = x
        p *= x
    end
    return p
end

@inline function _update_product!(op::F, v::Vector{T}, D::Matrix{T}, j::Int) where {F, T}
    m = length(v)
    p1 = one(T); p2 = one(T); p3 = one(T); p4 = one(T)
    i = 1
    @inbounds while i + 3 <= m
        x1 = op(v[i], D[i, j]);         v[i] = x1
        x2 = op(v[i + 1], D[i + 1, j]); v[i + 1] = x2
        x3 = op(v[i + 2], D[i + 2, j]); v[i + 2] = x3
        x4 = op(v[i + 3], D[i + 3, j]); v[i + 3] = x4
        p1 *= x1; p2 *= x2; p3 *= x3; p4 *= x4
        i += 4
    end
    @inbounds while i <= m
        x = op(v[i], D[i, j]); v[i] = x
        p1 *= x
        i += 1
    end
    return (p1 * p2) * (p3 * p4)
end

@inline function _update!(op::F, v::Vector{T}, D::Matrix{T}, j::Int) where {F, T}
    @inbounds @simd for i in eachindex(v)
        v[i] = op(v[i], D[i, j])
    end
    return v
end

@inline function _product(v::Vector{T}) where {T}
    p = one(T)
    @inbounds @simd for i in eachindex(v)
        p *= v[i]
    end
    return p
end

"""
    _gray_block_sum(D, v0, w, lo, hi)

Partial sum of the Gray-code series over the indices `lo ≤ k < hi`. The row-sum vector
is initialised directly from the Gray code `g_lo = lo ⊻ (lo >> 1)`. Blocks are therefore
independent, and the full series is the ordered sum of its blocks.
"""
function _gray_block_sum(D::Matrix{T}, v0::Vector{T}, w, lo::Int, hi::Int) where {T}
    v = copy(v0)
    g = lo ⊻ (lo >> 1)
    x = g
    while x != 0
        _update!(+, v, D, trailing_zeros(x) + 1)
        x &= x - 1
    end
    c = count_ones(g)
    acc = zero(T)
    if _needs_product(w, c)
        acc = _accumulate(acc, w, c, _product(v))
    end
    for k in (lo + 1):(hi - 1)
        b = trailing_zeros(k)
        g ⊻= 1 << b
        if (g >> b) & 1 == 1          # column b+1 enters the subset
            c += 1
            if _needs_product(w, c)
                acc = _accumulate(acc, w, c, _update_product!(+, v, D, b + 1))
            else
                _update!(+, v, D, b + 1)
            end
        else                          # column b+1 leaves the subset
            c -= 1
            if _needs_product(w, c)
                acc = _accumulate(acc, w, c, _update_product!(-, v, D, b + 1))
            else
                _update!(-, v, D, b + 1)
            end
        end
    end
    return acc
end

# Blocks of at least 2^MIN_BLOCK_BITS terms, at most 2^MAX_BLOCKS_LOG2 blocks. The block
# count depends only on the series length, never on the number of threads. Each block
# is summed sequentially, and the block sums are added in block order. The result is
# therefore bitwise identical for every thread count, including floating-point types.
_nblocks(nbits::Int) = 1 << clamp(nbits - MIN_BLOCK_BITS, 0, MAX_BLOCKS_LOG2)

"""
    _gray_sum(D, v0, w, nbits, threads) -> S

The full series over `k = 0, …, 2^nbits - 1`, split into contiguous blocks. With
`threads == true` and more than one Julia thread, blocks are distributed over tasks.
"""
function _gray_sum(D, v0::Vector, w, nbits::Int, threads::Bool)
    T = _partial_type(D)
    nb = _nblocks(nbits)
    len = (1 << nbits) ÷ nb
    partial = Vector{T}(undef, nb)
    ntasks = threads ? min(Threads.nthreads(), nb) : 1
    if ntasks == 1
        for b in 1:nb
            partial[b] = _gray_block_sum(D, v0, w, (b - 1) * len, b * len)
        end
    else
        tasks = Vector{Task}(undef, ntasks)
        for t in 1:ntasks
            tasks[t] = Threads.@spawn for b in t:ntasks:nb
                partial[b] = _gray_block_sum(D, v0, w, (b - 1) * len, b * len)
            end
        end
        foreach(wait, tasks)
    end
    s = partial[1]
    for b in 2:nb
        s += partial[b]
    end
    return s
end

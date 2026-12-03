# Split-word kernel: Int64 row sums and partial products, Int128 (wrapping) accumulation.
#
# In every Gray-code formula, the running row sum satisfies |v_i| ≤ r_i = Σ_j |a_ij|
# (Glynn: v_i = Σ_j δ_j a_ij; Ryser: v_i = Σ_{j∈S} a_ij). For small-integer matrices
# such as 0/1, the r_i are tiny although the permanent needs 128-bit accumulation.
#
# The rows are distributed over LANES = 4 lanes so that every lane's product bound
# Π_{i ∈ lane} r_i stays below 2^63. Each lane's product is then exact in Int64, and the
# four lane products are combined with two widening multiplies and one wrapping Int128
# multiply. The permanent is invariant under row permutations, so the rows are
# reordered with lane ℓ at positions ℓ, ℓ+4, ℓ+8, …. The loop then runs four independent
# one-cycle multiply chains instead of one serial chain of Int128 multiplies. Short lanes
# are padded with constant rows (v⁰ = 1, D = 0). Exact Int64 products embed faithfully
# into ℤ/2^128, so the result equals the plain Int128 kernel's.

const LANES = 4

struct SplitColumns
    D::Matrix{Int64}
end

"""
    _lane_layout(A) -> Union{Nothing, Vector{Int}}

A row order (with `0` marking padding rows) of length divisible by `LANES`, in which
rows `ℓ, ℓ+LANES, …` form lane `ℓ`. Each lane satisfies `Π r_i < 2^63`, and every row
satisfies `2 r_i < 2^63`, so that the Glynn differences `D = ±2a_ij` and the initial row
sums fit in `Int64` (see `_split_parts`). Rows are assigned longest-processing-time
first, each to the lane with the smallest log-bound. Returns `nothing` if no such
assignment is found.
"""
function _lane_layout(A::Matrix)
    m, n = size(A)
    logr = Vector{Float64}(undef, m)
    @inbounds for i in 1:m
        r = 0.0
        for j in 1:n
            r += _absf(A[i, j])
        end
        logr[i] = log2(max(r, 1.0)) + 1e-9      # rounding margin, cf. `_magnitude_bound`
        logr[i] < 61.99 || return nothing      # 2 r_i must stay below 2^63
    end
    lanes = [Int[] for _ in 1:LANES]
    load = zeros(LANES)
    for i in sortperm(logr; rev = true)
        ℓ = argmin(load)
        load[ℓ] + logr[i] < 62.99 || return nothing
        push!(lanes[ℓ], i)
        load[ℓ] += logr[i]
    end
    depth = maximum(length, lanes)
    order = zeros(Int, LANES * depth)
    for ℓ in 1:LANES, (t, i) in enumerate(lanes[ℓ])
        order[(t - 1) * LANES + ℓ] = i
    end
    return order
end

@inline function _split_update_product!(op::F, v::Vector{Int64}, D::Matrix{Int64}, j::Int) where {F}
    q1 = Int64(1); q2 = Int64(1); q3 = Int64(1); q4 = Int64(1)
    @inbounds for i in 1:LANES:length(v)
        x1 = op(v[i], D[i, j]);         v[i] = x1
        x2 = op(v[i + 1], D[i + 1, j]); v[i + 1] = x2
        x3 = op(v[i + 2], D[i + 2, j]); v[i + 2] = x3
        x4 = op(v[i + 3], D[i + 3, j]); v[i + 3] = x4
        q1 *= x1; q2 *= x2; q3 *= x3; q4 *= x4
    end
    return widemul(q1, q2) * widemul(q3, q4)
end

@inline function _split_product(v::Vector{Int64})
    q1 = Int64(1); q2 = Int64(1); q3 = Int64(1); q4 = Int64(1)
    @inbounds for i in 1:LANES:length(v)
        q1 *= v[i]; q2 *= v[i + 1]; q3 *= v[i + 2]; q4 *= v[i + 3]
    end
    return widemul(q1, q2) * widemul(q3, q4)
end

function _gray_block_sum(S::SplitColumns, v0::Vector{Int64}, w, lo::Int, hi::Int)
    D = S.D
    v = copy(v0)
    g = lo ⊻ (lo >> 1)
    x = g
    while x != 0
        _update!(+, v, D, trailing_zeros(x) + 1)
        x &= x - 1
    end
    c = count_ones(g)
    acc = Int128(0)
    if _needs_product(w, c)
        acc = _accumulate(acc, w, c, _split_product(v))
    end
    for k in (lo + 1):(hi - 1)
        b = trailing_zeros(k)
        g ⊻= 1 << b
        if (g >> b) & 1 == 1
            c += 1
            if _needs_product(w, c)
                acc = _accumulate(acc, w, c, _split_update_product!(+, v, D, b + 1))
            else
                _update!(+, v, D, b + 1)
            end
        else
            c -= 1
            if _needs_product(w, c)
                acc = _accumulate(acc, w, c, _split_update_product!(-, v, D, b + 1))
            else
                _update!(-, v, D, b + 1)
            end
        end
    end
    return acc
end

_partial_type(::Matrix{T}) where {T} = T
_partial_type(::SplitColumns) = Int128

# Rearrange the Int128 parts of a formula into the lane layout. Every entry of D and v⁰
# is bounded by 2·r_i < 2^63, so the narrowing to Int64 is exact.
function _split_parts(D::Matrix{Int128}, v0::Vector{Int128}, order::Vector{Int})
    M = length(order)
    Ds = zeros(Int64, M, size(D, 2))
    v0s = ones(Int64, M)
    for (p, i) in enumerate(order)
        i == 0 && continue
        v0s[p] = Int64(v0[i])
        for j in axes(D, 2)
            Ds[p, j] = Int64(D[i, j])
        end
    end
    return SplitColumns(Ds), v0s
end

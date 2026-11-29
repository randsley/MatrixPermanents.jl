# Definition-based evaluation (m ≤ n):
#
#     per(A) = Σ_{σ : [m] ↪ [n]} Π_{i=1}^m a_{i,σ(i)},
#
# summed by depth-first expansion along the rows (Laplace expansion of the permanent).
# Partial products are shared between permutations with a common prefix, and zero
# entries prune whole subtrees. Cost: at most Σ_{i=1}^m n!/(n-i)! multiply–adds
# (≈ e·n! for square matrices). Only ring operations are used.

function _naive(A::Matrix{T}) where {T}
    n = size(A, 2)
    return n <= 64 ? _naive_expand(A, 1, UInt64(0)) : _naive_expand(A, 1, falses(n))
end

# Columns in use are tracked in a bit mask (n ≤ 64) or a BitVector (wider matrices,
# which are only feasible for very few rows).
@inline _isused(used::UInt64, j::Int) = (used >> (j - 1)) & 1 == 1
@inline _isused(used::BitVector, j::Int) = @inbounds used[j]

function _naive_expand(A::Matrix{T}, i::Int, used::UInt64) where {T}
    m, n = size(A)
    s = zero(T)
    @inbounds for j in 1:n
        _isused(used, j) && continue
        a = A[i, j]
        iszero(a) && continue
        s += i == m ? a : a * _naive_expand(A, i + 1, used | (UInt64(1) << (j - 1)))
    end
    return s
end

function _naive_expand(A::Matrix{T}, i::Int, used::BitVector) where {T}
    m, n = size(A)
    s = zero(T)
    @inbounds for j in 1:n
        _isused(used, j) && continue
        a = A[i, j]
        iszero(a) && continue
        if i == m
            s += a
        else
            used[j] = true
            s += a * _naive_expand(A, i + 1, used)
            used[j] = false
        end
    end
    return s
end

# Column scans of the expansion tree, n · Σ_{i=0}^{m-1} n!/(n-i)!: every internal node
# at depth i scans the n columns of row i+1. Used by the cost model.
function _naive_scans(m::Int, n::Int)
    total = 0.0
    level = 1.0
    for i in 0:(m - 1)
        total += level
        level *= n - i
    end
    return n * total
end

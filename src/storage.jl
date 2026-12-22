# How the non-exact methods read a matrix and build their n × n results, so that a
# sparse matrix stays sparse. The core never depends on SparseArrays: the package
# extension MatrixPermanentsSparseArraysExt adds methods of these for SparseMatrixCSC.

# _foreach_stored(f, A): call f(i, j, x) for every entry of A that may be nonzero, with
# i, j counted from 1, column by column (rows increasing within a column). Generic
# matrices: every entry.
function _foreach_stored(f::F, A::AbstractMatrix) where {F}
    for (jj, j) in enumerate(axes(A, 2)), (ii, i) in enumerate(axes(A, 1))
        f(ii, jj, A[i, j])
    end
    return nothing
end

# Whether n × n results for A are returned sparse (extension: SparseMatrixCSC).
_is_sparse(::AbstractMatrix) = false

# The n × n SparseMatrixCSC with entries V at (I, J); defined by the extension, and only
# called for inputs that `_is_sparse`.
function _sparse_matrix end

# An n × n Float64 result with entries V at (I, J): sparse when `sparse`, else dense.
function _result_matrix(sparse::Bool, n::Int, I::Vector{Int}, J::Vector{Int},
                        V::Vector{Float64})
    sparse && return _sparse_matrix(n, I, J, V)
    M = zeros(n, n)
    for k in eachindex(I)
        M[I[k], J[k]] = V[k]
    end
    return M
end

# Compressed rows from coordinates (I[k], J[k]) in an n × n matrix: `ptr` and `perm`
# with the entries of row i at perm[ptr[i]:ptr[i+1]-1], in increasing column order.
# Coordinates in column order (as `_foreach_stored` gives them) need no sorting.
function _csr_order(n::Int, I::Vector{Int}, J::Vector{Int})
    ptr = zeros(Int, n + 1)
    for i in I
        ptr[i + 1] += 1
    end
    ptr[1] = 1
    for i in 1:n
        ptr[i + 1] += ptr[i]
    end
    perm = Vector{Int}(undef, length(I))
    next = ptr[1:n]
    for k in eachindex(I)
        i = I[k]
        perm[next[i]] = k
        next[i] += 1
    end
    for i in 1:n
        r = ptr[i]:(ptr[i + 1] - 1)
        issorted(view(perm, r); by = k -> J[k]) || sort!(view(perm, r); by = k -> J[k])
    end
    return ptr, perm
end

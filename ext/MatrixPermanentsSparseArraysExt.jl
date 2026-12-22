"""
    MatrixPermanentsSparseArraysExt

`SparseMatrixCSC` input for the non-exact methods (`permanent_bounds`,
`bethe_permanent`, `MatrixPermanents.sinkhorn`, `MatrixPermanents.dominance`,
`permanent_estimate`): they read only the stored entries and return their n × n results
(`beliefs`, `S`, `marginals`) as `SparseMatrixCSC`, so memory stays O(nnz). Stored
zeros are ignored. See `src/storage.jl` for the hooks.
"""
module MatrixPermanentsSparseArraysExt

using MatrixPermanents
using SparseArrays: SparseMatrixCSC, sparse, nzrange, rowvals, nonzeros

const MP = MatrixPermanents

function MP._foreach_stored(f::F, A::SparseMatrixCSC) where {F}
    rv = rowvals(A)
    nz = nonzeros(A)
    for j in 1:size(A, 2), t in nzrange(A, j)
        f(rv[t], j, nz[t])
    end
    return nothing
end

MP._is_sparse(::SparseMatrixCSC) = true

MP._sparse_matrix(n::Int, I::Vector{Int}, J::Vector{Int}, V::Vector{Float64}) =
    sparse(I, J, V, n, n)

end

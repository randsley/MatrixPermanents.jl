"""
    MatrixPermanents

Fast, exact-capable matrix permanents for square and rectangular matrices over any
`Number` type. See [`permanent`](@ref).
"""
module MatrixPermanents

export permanent

include("thresholds.jl")
include("gray.jl")
include("bigint.jl")
include("splitword.jl")
include("formulas.jl")
include("modular.jl")
include("dft.jl")
include("naive.jl")
include("structured.jl")
include("treewidth.jl")
include("bounds.jl")
include("pipelines.jl")
include("api.jl")

end

"""
    MatrixPermanents

Fast, exact-capable matrix permanents for square and rectangular matrices over any
`Number` type. See [`permanent`](@ref).
"""
module MatrixPermanents

export permanent, logpermanent, permanent_minors, permanent_bounds, bethe_permanent, permanent_estimate,
       sample_permutations,
       hafnian, loop_hafnian, permanental_polynomial

# Public but not exported (`plan` is a common name): `MatrixPermanents.plan(A)`.
@static if VERSION >= v"1.11.0-DEV.469"
    eval(Meta.parse("public plan, dominance, PermanentPlan, exact_halving, sinkhorn, BethePermanent, PermanentEstimate"))
end

include("thresholds.jl")
include("gray.jl")
include("bigint.jl")
include("splitword.jl")
include("formulas.jl")
include("modular.jl")
include("dft.jl")
include("naive.jl")
include("structured.jl")
include("storage.jl")
include("dulmage.jl")
include("treewidth.jl")
include("bounds.jl")
include("pipelines.jl")
include("api.jl")
include("logscale.jl")
include("minors.jl")
include("approx.jl")
include("plan.jl")
include("estimate.jl")
include("walk.jl")
include("sis.jl")
include("estimators.jl")
include("samples.jl")
include("hafnian.jl")
include("polynomial.jl")

end

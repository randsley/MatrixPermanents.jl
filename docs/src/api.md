```@meta
CurrentModule = MatrixPermanents
DocTestSetup = :(using MatrixPermanents)
```

# API

The package exports two functions: [`permanent`](@ref), which is exact or accurate to
floating-point rounding, and [`permanent_estimate`](@ref), a randomised estimate with
error bars for matrices too large for `permanent`. [`MatrixPermanents.plan`](@ref)
shows what `permanent` would do with a matrix, without computing the permanent, and
[`MatrixPermanents.exact_halving`](@ref) lets a custom number type use Glynn's formula.

## How do I …?

| Task | Call |
|:-----|:-----|
| compute a permanent | `permanent(A)` |
| get an exact integer that cannot overflow | `permanent(BigInt, A)` (or `Int128`) |
| keep fractions exact | `permanent(Rational{BigInt}, A)` |
| get a floating-point value of an integer matrix | `permanent(Float64, A)` |
| permanent of an m×n matrix, m < n | `permanent(A)`: sum over injective maps rows → columns |
| use a particular method | `permanent(A; method = :ryser)`, see [`permanent`](@ref) for the list |
| check an integer result independently | compare with `permanent(A; method = :dft)` |
| see which method `:auto` picks, and why | `MatrixPermanents.plan(A)` |
| see how a sparse square matrix factorises, or why its permanent is zero | `MatrixPermanents.plan(A).decomposition` (perfect matching, block sizes, entries on no perfect matching) and `.note` |
| get a permanent too large for its type, on a log scale | `logpermanent(A)`: the log of the absolute value and the sign (the phase for complex `A`) |
| get every minor per(A without row i, column j) at once | `permanent_minors(A)`: an n×n matrix, in about n times the cost of one permanent |
| bracket the permanent of a large non-negative matrix, with a guarantee | `permanent_bounds(A)`: certified `(loglower, logupper)` in polynomial time |
| approximate it, with edge marginals | `bethe_permanent(A)`: the Bethe permanent, its beliefs (approximate marginals) and a certified bracket |
| scale a non-negative matrix to doubly stochastic | `MatrixPermanents.sinkhorn(A)`: `S`, `logr`, `logc`; `log per(A) = log per(S) - sum(logr) - sum(logc)` |
| estimate how long a call will take | `MatrixPermanents.plan(A).cost * 7.5e-11` seconds, roughly |
| run on one thread (e.g. inside your own `Threads.@threads` loop) | `permanent(A; threads = false)` |
| run on a GPU | `using CUDA` (or `Metal`), then `permanent(A; backend = CUDABackend())` |
| estimate a permanent too large to compute | `permanent_estimate(A; method = :auto)`: exact, walk or Bethe per block, with standard error and certified bounds |
| estimate a diagonally (or permutationally) dominant permanent to a relative error | `permanent_estimate(A; method = :walk, rtol = 0.01)`: Mann's walk estimator, for dominance factor μ ≥ 1.25 |
| count perfect matchings of a general (non-bipartite) graph | `hafnian(A)` for symmetric `A`; `loop_hafnian(A)` counts matchings with loops weighted by the diagonal |
| get the coefficients of per(xI + A), or of per(I + λA) in λ | `permanental_polynomial(A)` (exact entries): `[1, tr A, …, per A]` |
| sample a large sparse or weighted non-negative matrix with fewer wasted trajectories | `permanent_estimate(A; method = :sis, proposal = :bp)` (what `:auto` uses) |
| keep a large sparse matrix sparse | `using SparseArrays`, then pass a `SparseMatrixCSC` to `permanent_bounds`, `bethe_permanent`, `MatrixPermanents.sinkhorn`, `MatrixPermanents.dominance` or `permanent_estimate`: memory proportional to the nonzeros, sparse `beliefs`, `S` and `marginals` |
| estimate the permanent of a large sparse non-negative matrix | `permanent_estimate(A; method = :sis, nsamples = 10^5)`: unbiased sequential importance sampling, with effective sample size and a certified bracket |
| estimate edge marginals a_ij per(A_ij)/per(A) of a non-negative matrix | `permanent_estimate(A; method = :sis, marginals = true).marginals` |
| estimate anything else about the weighted permutations (covariances, cycle lengths, …) | `sample_permutations(f, A)`: calls `f(σ, logw)` for each sampled permutation and its log weight |
| estimate any square permanent with an additive guarantee | `permanent_estimate(A; nsamples = 10^7)` (Gurvits): estimate, standard error and a guaranteed bound |
| see whether the walk estimator applies | `MatrixPermanents.dominance(A).mu` (the walk needs ``\mu > 1``, `:auto` ``\mu \ge 1.25``), or `MatrixPermanents.plan(A).regime` |
| make an estimate reproducible | `permanent_estimate(A; seed = 1)`; the result is the same on any number of threads |
| use my own commutative ring | define `+`, `-`, `*`, `zero`, `one`; for Glynn also [`exact_halving`](@ref MatrixPermanents.exact_halving) |

```jldoctest
julia> A = [1 2 3; 4 5 6; 7 8 10];

julia> permanent(A)
463

julia> permanent(Float64, A), permanent(A; method = :dft)
(463.0, 463)

julia> p = MatrixPermanents.plan(A);

julia> p.method, p.arithmetic, p.result_type
(:naive, "Int64 (wrapping)", Int64)
```

## Reference

```@docs
permanent
logpermanent
permanent_minors
permanent_bounds
bethe_permanent
MatrixPermanents.BethePermanent
MatrixPermanents.sinkhorn
permanent_estimate
MatrixPermanents.PermanentEstimate
sample_permutations
hafnian
loop_hafnian
permanental_polynomial
MatrixPermanents.plan
MatrixPermanents.PermanentPlan
MatrixPermanents.dominance
MatrixPermanents.exact_halving
```

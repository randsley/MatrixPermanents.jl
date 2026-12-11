```@meta
CurrentModule = MatrixPermanents
DocTestSetup = :(using MatrixPermanents)
```

# API

The package exports one function, [`permanent`](@ref). [`MatrixPermanents.plan`](@ref)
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
| estimate how long a call will take | `MatrixPermanents.plan(A).cost * 7.5e-11` seconds, roughly |
| run on one thread (e.g. inside your own `Threads.@threads` loop) | `permanent(A; threads = false)` |
| run on a GPU | `using CUDA` (or `Metal`), then `permanent(A; backend = CUDABackend())` |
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
MatrixPermanents.plan
MatrixPermanents.PermanentPlan
MatrixPermanents.exact_halving
```

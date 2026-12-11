# # Exact arithmetic
#
# Permanents of integer matrices are integers, often far too large for a machine word,
# and in counting problems only the exact value is any use. This tutorial shows how
# `permanent` handles integers, rationals and Gaussian integers exactly, how to get a
# second, independent answer, and how to use your own number types, including rings
# where 2 cannot be divided out and semirings with no subtraction at all.

using MatrixPermanents

# ## Machine integers: a correct value or an error
#
# For an `Int` matrix the result is an `Int`. A banded 0/1 matrix with three diagonals
# has a Fibonacci number as its permanent: ``\operatorname{per} = F_{n+1}``.

tridiagonal(n) = [abs(i - j) <= 1 ? 1 : 0 for i in 1:n, j in 1:n]
fibonacci(n) = (a = big(0); b = big(1); for _ in 1:n; a, b = b, a + b; end; a)
[permanent(tridiagonal(n)) for n in 1:12]

# ``F_{93}`` is the first Fibonacci number beyond `typemax(Int64)`. Up to ``n = 91`` the
# `Int` result is exact; from ``n = 92`` on, `permanent` throws instead of returning a
# wrapped-around number:

permanent(tridiagonal(91)) == fibonacci(92)

#-

try
    permanent(tridiagonal(92))
catch e
    e
end

# The fix is to ask for a wider result type. `Int128` holds up to about ``1.7·10^{38}``,
# `BigInt` any size:

permanent(Int128, tridiagonal(92)) == fibonacci(93)

#-

permanent(BigInt, tridiagonal(500)) == fibonacci(501)

# ## Why the answer is never silently wrong
#
# Before computing, `permanent` bounds ``|\operatorname{per}(A)|`` from the entries (by
# the product of the row sums of ``|a_{ij}|``, the same for columns, and the
# Carlen–Lieb–Loss bound). The bound picks the arithmetic:
#
# * if the bound fits in 63 bits (with room for the power of two that Glynn's formula
#   divides out), the computation runs in plain `Int64`. Its
#   intermediate values may overflow and wrap around, but wrapping arithmetic is exact
#   modulo ``2^{64}``, and a number known to lie in ``(-2^{63}, 2^{63})`` is determined
#   by its residue. The final value is therefore exact;
# * the same with `Int128`;
# * beyond 128 bits, the permanent is computed modulo several 62-bit primes and put
#   together by the Chinese remainder theorem (multi-modular arithmetic), again with
#   enough primes to cover the bound; `BigInt` is used where that does not apply.
#
# Only at the end is the exact value converted to the requested result type, which is
# where an `OverflowError` can arise. [`MatrixPermanents.plan`](@ref) shows the choice:

for (name, A) in ("entries up to 9, 10×10" => rand(-9:9, 10, 10),
                  "entries up to 9, 22×22" => rand(-9:9, 22, 22),
                  "entries up to 2^40, 22×22" => rand(-2^40:2^40, 22, 22))
    println(rpad(name, 28), MatrixPermanents.plan(BigInt, A).arithmetic)
end

# Large entries do not make the computation much slower: the 22×22 matrix with 40-bit
# entries takes under a second on one thread, as 32 residue computations run side by
# side.

# ## Rationals
#
# Rational matrices are exact too. Each row is multiplied by the least common multiple
# of its denominators, the integer permanent is computed as above, and the product of
# the multipliers is divided out. The result is a `Rational` of the input's integer
# type:

Q = [1//2 1//3 1//4; 1//5 1//6 1//7; 1//8 1//9 1//10]
permanent(Q)

# A brute-force check over the six permutations:

sum(Q[1, p[1]] * Q[2, p[2]] * Q[3, p[3]] for p in
    ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)))

# Numerators and denominators grow quickly. When they do not fit in `Int`, the error
# says so, and `Rational{BigInt}` gives the exact value:

H = [1 // (i + j - 1) for i in 1:8, j in 1:8]            # the 8×8 Hilbert matrix
try
    permanent(H)
catch e
    e
end

#-

permanent(Rational{BigInt}, H)

# ## Gaussian integers and Booleans
#
# `Complex{Int}` entries give exact Gaussian-integer results, with the same bound and
# the same arithmetic tiers. The matrix of powers ``i^{jk}`` of the imaginary unit:

G = [im^(j * k) for j in 0:7, k in 0:7]
permanent(G)

# The same value from the definition, summing over all ``8! = 40320`` permutations:

permanent(G) == permanent(G; method = :naive)

# `Bool` matrices are counted as integers: the result is the number of perfect
# matchings, an `Int`.

permanent(rand(Bool, 12, 12)) isa Int

# ## A second, independent answer
#
# `method = :dft` computes the permanent of an integer, rational or Gaussian-integer
# matrix by a different formula (a discrete-Fourier-transform form, evaluated modulo
# primes). It shares no arithmetic with the Ryser and Glynn formulas, so agreement is a
# strong check of a result that matters:

A = rand(-1000:1000, 16, 16)
permanent(BigInt, A) == permanent(BigInt, A; method = :dft)

# ## Your own number types
#
# `permanent` works for any `Number` type with `+`, `-`, `*`, `zero` and `one` defined:
# a commutative ring. As an example, the integers modulo 8:

struct Mod8 <: Number
    x::UInt8
    Mod8(x::Integer) = new(UInt8(mod(x, 8)))
end
Base.:+(a::Mod8, b::Mod8) = Mod8(Int(a.x) + Int(b.x))
Base.:-(a::Mod8, b::Mod8) = Mod8(Int(a.x) - Int(b.x))
Base.:-(a::Mod8) = Mod8(-Int(a.x))
Base.:*(a::Mod8, b::Mod8) = Mod8(Int(a.x) * Int(b.x))
Base.zero(::Type{Mod8}) = Mod8(0)
Base.one(::Type{Mod8}) = Mod8(1)
Base.iszero(a::Mod8) = a.x == 0          # optional: lets the structured methods skip zeros

A = rand(0:7, 10, 10)
permanent(Mod8.(A)) == Mod8(permanent(BigInt, A))

# Glynn's formula, often the fastest for dense matrices, divides by ``2^{n-1}``. In
# ``\mathbb{Z}/8\mathbb{Z}`` that is impossible, so `permanent` uses Ryser's
# division-free formula. An explicit request for Glynn is refused with an
# `ArgumentError`: "method = :glynn divides by 2^(n-1), which is not exact for element
# type Mod8; use method = :ryser, or define
# MatrixPermanents.exact_halving(::Type{Mod8}) = true".

try
    permanent(Mod8.(A); method = :glynn)
catch e
    e isa ArgumentError
end

# A type where dividing by 2 *is* exact can opt in, by defining
# `MatrixPermanents.exact_halving` and division by an integer. The prime field
# ``\mathrm{GF}(7)``, where ``x / d`` multiplies by the inverse of ``d`` modulo 7:

struct GF7 <: Number
    x::Int
    GF7(x::Integer) = new(mod(x, 7))
end
Base.:+(a::GF7, b::GF7) = GF7(a.x + b.x)
Base.:-(a::GF7, b::GF7) = GF7(a.x - b.x)
Base.:-(a::GF7) = GF7(-a.x)
Base.:*(a::GF7, b::GF7) = GF7(a.x * b.x)
Base.zero(::Type{GF7}) = GF7(0)
Base.one(::Type{GF7}) = GF7(1)
Base.iszero(a::GF7) = a.x == 0
Base.:/(a::GF7, d::Integer) = a * GF7(invmod(d, 7))
MatrixPermanents.exact_halving(::Type{GF7}) = true

A = rand(0:6, 22, 22)
MatrixPermanents.plan(GF7.(A)).method

#-

permanent(GF7.(A)) == GF7(permanent(BigInt, A))

# Glynn's formula on a *rectangular* ``m×n`` matrix also divides by ``(n-m)!``, which is
# zero in ``\mathrm{GF}(7)`` once ``n - m \ge 7``. So opted-in types use Glynn only for
# square matrices, and Ryser for rectangular ones.

# ## Semirings: no subtraction at all
#
# Some useful "sums of products" have no subtraction. In the max-plus semiring, ``+``
# is `max` and ``×`` is `+`; the permanent becomes
# ``\max_\sigma \sum_i a_{i,\sigma(i)}``, the score of the best assignment of rows to
# columns.

struct MaxPlus <: Number
    x::Float64
end
Base.:+(a::MaxPlus, b::MaxPlus) = MaxPlus(max(a.x, b.x))
Base.:*(a::MaxPlus, b::MaxPlus) = MaxPlus(a.x + b.x)
Base.zero(::Type{MaxPlus}) = MaxPlus(-Inf)
Base.one(::Type{MaxPlus}) = MaxPlus(0.0)
Base.iszero(a::MaxPlus) = a.x == -Inf

# Ryser's and Glynn's formulas need subtraction, but `:naive`, `:frontier`,
# `:treewidth` and `:multiset_dp` only add products, so they work here. `MaxPlus`
# defines no `-`, and `permanent` notices: `:auto` chooses among those methods. Four
# workers and four jobs, with the score of each pairing:

score = [7 3 9 2; 4 8 6 5; 9 2 7 4; 3 6 5 8]
permanent(MaxPlus.(score)).x

# A method that subtracts is refused with an `ArgumentError`, whose message says that
# `:ryser` subtracts, that `MaxPlus` defines no `-`, and which methods to use instead:

try
    permanent(MaxPlus.(score); method = :ryser)
catch err
    err isa ArgumentError
end

# The best assignment found by checking all ``4! = 24`` of them:

maximum(score[1, p[1]] + score[2, p[2]] + score[3, p[3]] + score[4, p[4]]
        for p in Iterators.product(1:4, 1:4, 1:4, 1:4) if allunique(p))

# For a large sparse score matrix (a pairing is only possible between nearby rows and
# columns) `:auto` uses `:frontier`, as for numbers. Specialised algorithms such as
# the Hungarian method solve the assignment problem faster; the point here is that the
# permanent's structure-aware methods carry over to any semiring.

band_score = [abs(i - j) <= 2 ? MaxPlus(Float64(mod(3i + 5j, 11))) : zero(MaxPlus)
              for i in 1:300, j in 1:300]
MatrixPermanents.plan(band_score).method

#-

best = permanent(band_score)
best.x

# The tree-decomposition method agrees:

permanent(band_score; method = :treewidth) == best

# ## Summary
#
# * `Int` results are exact or throw an `OverflowError`; ask for `Int128` or `BigInt`.
# * Rationals and Gaussian integers are exact; `Rational{BigInt}` avoids overflow.
# * `method = :dft` is an independent exact check.
# * Any commutative ring works; types with exact halving can opt in to Glynn's formula.
# * Over semirings such as max-plus, `:auto` uses only the methods that do not
#   subtract.

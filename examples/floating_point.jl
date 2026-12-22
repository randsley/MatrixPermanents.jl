# # Floating point and accuracy
#
# Most permanents in applications (boson sampling amplitudes, likelihoods, probabilities)
# are computed in floating point. This tutorial shows how accurate those results are,
# where digits can be lost, what `permanent` does about it, and how to check a result
# that matters.

using MatrixPermanents, Random, Printf
rng = Xoshiro(7);

# ## Measuring the error
#
# A floating-point matrix has an exact permanent: its entries are binary fractions, so
# converting them to `Rational{BigInt}` loses nothing, and `permanent` computes the
# permanent of rationals exactly. That gives the exact answer for the *same* input,
# which is what we compare against throughout.

exact(A) = permanent(Rational{BigInt}.(A))
relerr(x, A) = Float64(abs(big(x) - exact(A)) / abs(exact(A)));

# For random matrices of size about 20 the relative error is around ``10^{-12}``, a
# few thousand times the machine epsilon ``2.2·10^{-16}``; it grows slowly with the
# size:

A = randn(rng, 22, 22)
relerr(permanent(A), A)

#-

A = rand(rng, 22, 22)
relerr(permanent(A), A)

# `Float32` and `Float16` matrices are accumulated in `Float64` and rounded once at the
# end; `ComplexF64` works like `Float64`.

A32 = rand(rng, Float32, 16, 16)
permanent(A32) == Float32(permanent(Float64.(A32)))

# ## Where digits can be lost
#
# The dense methods, Ryser's and Glynn's formulas, sum over subsets of columns with
# alternating signs. Their rounding error is a small multiple of the machine epsilon
# times the *largest terms* of the sum, not times the permanent. When the permanent is
# much smaller than those terms, the leading digits cancel and the error is large in
# relative terms. Three situations make this happen.
#
# ### 1. The permanent itself nearly cancels
#
# A signed matrix can have a permanent far smaller than its entries suggest. Some
# ``12×12`` matrices of ``±1`` have permanent exactly 0; perturbing one slightly gives
# a permanent of a few hundredths, while the permanent of the absolute values is about
# ``5·10^8``:

seed = findfirst(s -> permanent(rand(Xoshiro(s), (-1, 1), 12, 12)) == 0, 1:10_000)
P = rand(Xoshiro(seed), (-1, 1), 12, 12) .+ 1e-6 .* randn(rng, 12, 12)
Float64(exact(P)), Float64(exact(abs.(P)))

#-

relerr(permanent(P), P)

# About seven digits are lost. The absolute error is tiny compared with the size of the
# terms; only the relative error is large, because the problem itself is
# ill-conditioned, and every method suffers. Only higher precision or exact arithmetic
# helps here.
#
# ### 2. Repeated columns, with the multiset series
#
# For matrices with few distinct columns the fast multiset series (Ryser's formula
# grouped by column classes) adds large terms of alternating sign. The matrices of the
# Bapat–Beg formula for order statistics are an example: two classes of 30 identical
# columns each.

F = rand(rng, 60)
M = hcat(repeat(F, 1, 30), repeat(1 .- F, 1, 30))
relerr(permanent(M; method = :multiset), M)

# For nonnegative floating-point matrices `:auto` uses `:multiset_dp` instead, a
# dynamic programme that adds only nonnegative terms, so nothing cancels:

MatrixPermanents.plan(M).method, relerr(permanent(M), M)

# The same holds for `:frontier` and `:treewidth`, the methods for sparse matrices:
# they only add products of entries, so on nonnegative matrices their results are
# accurate to a few units in the last place.

S = [abs(i - j) <= 2 ? rand(rng) : 0.0 for i in 1:200, j in 1:200]
MatrixPermanents.plan(S).method, relerr(permanent(S), S)

# ### 3. Columns of very different scales
#
# Ryser's and Glynn's largest terms are dominated by the largest columns. If the
# columns differ in scale by many orders of magnitude, as likelihood ratios often do,
# the small columns' contributions are lost against the large ones. For *square*
# matrices `permanent` removes this problem: it scales each row and then each column by
# a power of two, which is exact in binary floating point, computes the permanent of
# the balanced matrix, and multiplies the scale factors back. Columns spanning nine
# orders of magnitude:

scales = repeat([1.0, 1e-3, 1e-6, 1e-9]', 20, 5)
A = rand(rng, 20, 20) .* scales
relerr(permanent(A), A)

# A *rectangular* matrix cannot be balanced this way. Scaling a row multiplies every
# term by the same factor, so it is harmless but useless; scaling a column would weight
# only the assignments that use that column. So the cancellation remains:

R = rand(rng, 12, 18) .* repeat([1.0, 1e-4, 1e-8]', 12, 6)
relerr(permanent(R), R)

# Here the result has no correct digits. The forensic example (victim identification)
# meets exactly this situation with real likelihood ratios.

# ## Checking a result
#
# Three ways to check a floating-point permanent, from cheapest to most certain.
#
# **Compare two methods.** Glynn's and Ryser's formulas round differently, so their
# difference indicates the size of the error (though it can understate it):

A = randn(rng, 22, 22)
g, r = permanent(A; method = :glynn), permanent(A; method = :ryser)
@printf("relative difference %.1e, actual errors %.1e and %.1e\n",
        abs(g - r) / abs(g), relerr(g, A), relerr(r, A))

# **Recompute in higher precision.** `BigFloat` works with every method; raise the
# precision with `setprecision`. It is much slower than `Float64`:

big_result = setprecision(256) do
    permanent(big.(R))
end
relerr(big_result, R)

# **Compute exactly.** For moderate sizes the exact permanent of the floating-point
# input is affordable, and it removes the question entirely. For the rectangular
# matrix above:

@elapsed exact(R)

# When the inputs are themselves decimal numbers given to a few significant digits
# (measurements, published ratios), it can be more natural to convert them with
# `rationalize` and work with exact rationals from the start.

# ## Summary
#
# * Random and well-scaled matrices: errors of ``10^{-13}`` or better.
# * Nonnegative matrices with repeated columns, bands or tree-like sparsity: `:auto`
#   uses methods that do not cancel, accurate to a few units in the last place.
# * Square matrices with columns of very different scales: balanced automatically.
# * Rectangular matrices with columns of very different scales, and signed matrices
#   whose permanent nearly cancels: digits can be lost. Check with a second method, with
#   `BigFloat`, or exactly with `Rational{BigInt}`.

# # Getting started
#
# This tutorial introduces the permanent and the main function of the package,
# `permanent`: what it computes, what it returns for each kind of input, how it treats
# rectangular matrices, and how large a matrix it can handle. Later tutorials go deeper
# into exact arithmetic, floating point, structured matrices and performance; the
# performance tutorial also covers `permanent_estimate`, for matrices too large to
# compute.

using MatrixPermanents
using LinearAlgebra: det

# ## The permanent
#
# The permanent of an ``n×n`` matrix ``A`` is the determinant without the signs:
#
# ```math
# \operatorname{per}(A) = \sum_{\sigma \in S_n} \prod_{i=1}^{n} a_{i,\sigma(i)},
# \qquad
# \det(A) = \sum_{\sigma \in S_n} \operatorname{sgn}(\sigma) \prod_{i=1}^{n} a_{i,\sigma(i)}.
# ```
#
# For a ``2×2`` matrix, ``\operatorname{per}\begin{pmatrix} a & b \\ c & d \end{pmatrix}
# = ad + bc``:

A = [1 2; 3 4]
permanent(A), det(A)

# The missing signs make a large difference. The determinant can be computed by
# elimination in ``O(n^3)`` operations; no such shortcut is known for the permanent, and
# computing it is #P-hard in general (L. G. Valiant, *The complexity of computing the
# permanent*, Theor. Comput. Sci. 8 (1979) 189–201,
# [doi:10.1016/0304-3975(79)90044-6](https://doi.org/10.1016/0304-3975(79)90044-6)). The package uses the best known
# exact formulas, which take about ``2^n n`` operations for a dense matrix, and much
# less for matrices with structure.
#
# Every one of the ``n!`` permutations contributes a product. So the all-ones matrix has
# permanent ``n!``, and a permutation matrix has permanent 1, since only one
# permutation picks a nonzero entry in every row:

permanent(ones(Int, 10, 10)) == factorial(10)

#-

P = [0 1 0 0; 0 0 0 1; 1 0 0 0; 0 0 1 0]
permanent(P)

# ## Counting with 0/1 matrices
#
# For a 0/1 matrix, a product is 1 exactly when the permutation stays on the ones. The
# permanent therefore counts the permutations allowed by the pattern, or equivalently
# the perfect matchings of the bipartite graph whose edges are the ones. For example,
# the permutations of ``1,\dots,n`` with no fixed point (derangements) are those allowed
# by the matrix with zeros on the diagonal:

derangement_matrix(n) = [i == j ? 0 : 1 for i in 1:n, j in 1:n]
[permanent(derangement_matrix(n)) for n in 1:10]

# These are the derangement numbers ``!n = 0, 1, 2, 9, 44, 265, \dots`` for
# ``n = 1, 2, 3, \dots``, which satisfy ``!n = (n-1)\,(!(n-1) + !(n-2))`` with
# ``!0 = 1``:

function derangements(n)
    a, b = 1, 0                          # !0, !1
    for k in 2:n
        a, b = b, (k - 1) * (a + b)
    end
    return n == 0 ? a : b
end
all(permanent(derangement_matrix(n)) == derangements(n) for n in 1:15)

# The research examples in this documentation use the same idea to count Kekulé
# structures of molecules and domino tilings of boards.

# ## What `permanent` returns
#
# The result has the element type of the matrix, widened to at least `Int` for
# integers. Integer, rational and Gaussian-integer results are exact.

permanent([1 2; 3 4]) |> typeof

#-

permanent([1//2 1//3; 1//5 1//7])

#-

permanent([1+2im 3; 4 5-1im])

#-

permanent(Bool[1 1 0; 0 1 1; 1 0 1])          # a count, returned as an Int

#-

permanent([0.5 0.25; 1.0 2.0])

#-

permanent(Float32[1 2; 3 4])

# The first argument can name the result type. The matrix is converted first, so
# `permanent(T, A)` is `permanent(T.(A))`:

permanent(BigInt, ones(Int, 25, 25))

#-

permanent(Float64, [1 2; 3 4])

# An integer result that does not fit throws an `OverflowError` instead of wrapping
# around; the message says what to do. The second tutorial covers exact arithmetic in
# detail.

try
    permanent(ones(Int, 21, 21))
catch e
    e
end

# ## Rectangular matrices
#
# For an ``m×n`` matrix with ``m \le n`` the permanent sums over the injective maps
# ``\sigma`` from rows to columns: each row picks a different column.

R = [1 2 3; 4 5 6]
permanent(R)

# Here the six maps give ``1·5 + 1·6 + 2·4 + 2·6 + 3·4 + 3·5 = 58``. A brute-force
# check over all pairs of distinct columns:

sum(R[1, j] * R[2, k] for j in 1:3, k in 1:3 if j != k)

# For ``m > n`` the transpose is used, so `permanent(A) == permanent(transpose(A))`
# always holds:

permanent([1 4; 2 5; 3 6]) == permanent(R)

# A matrix with no rows (or no columns) has exactly one injective map, the empty one,
# so its permanent is 1:

permanent(zeros(Int, 0, 5))

# Rectangular permanents count partial matchings: in the forensic example, the rows are
# victims and the columns candidate families, and not every family has a victim.

# ## How large a matrix?
#
# A dense ``n×n`` matrix takes time proportional to about ``2^n n``: each extra row
# doubles the time. [`MatrixPermanents.plan`](@ref) estimates the cost without
# computing anything. Its rough time assumes one thread:

function roughly(seconds)
    two(x) = x >= 10 ? string(round(Int, x)) : string(round(x; sigdigits = 2))
    seconds < 1 && return two(1e3 * seconds) * " ms"
    seconds < 3600 && return two(seconds) * " s"
    seconds < 86400 && return two(seconds / 3600) * " hours"
    return two(seconds / 86400) * " days"
end
for n in (20, 25, 30, 35, 40)
    p = MatrixPermanents.plan(rand(n, n))
    println("n = $n:  method $(p.method), roughly ", roughly(p.cost * 7.5e-11))
end

# So dense matrices up to about ``n = 30`` take seconds, and every further 10 rows cost a
# factor of about a thousand. Threads divide the time by up to the number of cores
# (start Julia with `julia -t auto`).
#
# Structured matrices go much further. A sparse matrix whose nonzeros follow a band, or
# a tree-like pattern, takes time roughly linear in its size. This ``1000×1000``
# "arrowhead" matrix (a diagonal plus a full first row and column) is computed in a
# fraction of a second, and its permanent has a closed form, ``2^{1000} + 999 · 2^{998}``:

arrowhead = [i == j ? 2 : (i == 1 || j == 1 ? 1 : 0) for i in 1:1000, j in 1:1000]
permanent(BigInt, arrowhead) == big(2)^1000 + 999 * big(2)^998

# `permanent` finds this structure by itself (the default `method = :auto`). The plan
# shows what it found:

MatrixPermanents.plan(BigInt, arrowhead)

# ## Keywords
#
# `permanent(A; method = :auto, threads = true, backend = nothing)`:
#
# * `method` chooses the algorithm. `:auto` estimates the cost of every applicable
#   method and runs the cheapest; naming one (`:ryser`, `:glynn`, `:frontier`, …) runs
#   it, or refuses with an `ArgumentError` that explains why it cannot. All methods give
#   the same value.
# * `threads = false` runs on one thread. The result is bitwise the same either way.
# * `backend` runs the computation on a GPU (see the GPU tutorial).

B = [3 1 4; 1 5 9; 2 6 5]
[permanent(B; method = m) for m in (:naive, :ryser, :glynn, :dft, :frontier, :treewidth)]

# ## Where next
#
# * **Exact arithmetic**: integers of any size, rationals, overflow, custom number
#   types, and an independent cross-check.
# * **Floating point and accuracy**: when a floating-point permanent can lose digits,
#   and how to tell.
# * **Structure and `:auto`**: blocks, repeated columns, bands and tree-like sparsity.
# * **Performance**: threads, determinism, and many small permanents.
# * The research examples, from boson sampling to forensic genetics.

# # Structure and `:auto`
#
# A dense ``n×n`` permanent takes time proportional to ``2^n``, so ``n = 30`` takes
# seconds and ``n = 60`` is out of reach. Many matrices met in practice are not dense,
# though: they are sparse, split into blocks, or repeat a few columns many times. With
# the default `method = :auto`, `permanent` looks for four kinds of structure and uses
# the cheapest method that applies. This tutorial shows each kind, how to see what
# `:auto` found with [`MatrixPermanents.plan`](@ref), and when to choose a method
# yourself.

using MatrixPermanents, Random
rng = Xoshiro(2026);

# Timings below are from the machine that built this page; each is the second of two
# runs, so compilation is not included.

function timed(f)
    f()
    return round(@elapsed(f()); sigdigits = 2)
end;

# ## Blocks
#
# If the rows and columns split into groups such that every nonzero entry joins a row
# group to its own column group, the matrix is block diagonal up to a permutation of
# rows and columns. Every permutation then stays inside the blocks, and the permanent
# is the product of the blocks' permanents. Here are four dense ``15×15`` blocks, with
# rows and columns shuffled so that the blocks are no longer visible:

blocks = [rand(rng, 0:3, 15, 15) for _ in 1:4]
B = zeros(Int, 60, 60)
for (k, b) in enumerate(blocks)
    B[15k-14:15k, 15k-14:15k] .= b
end
B = B[randperm(rng, 60), randperm(rng, 60)]
p = MatrixPermanents.plan(BigInt, B)
p.method, length(p.blocks)

#-

permanent(BigInt, B) == prod(permanent(BigInt, b) for b in blocks)

# As a dense ``60×60`` matrix this would take years; as four blocks it takes
# milliseconds:

timed(() -> permanent(BigInt, B))

# If some block has more rows than columns, no permutation can avoid a zero and the
# permanent is 0; `permanent` returns that without computing anything.

# ## Repeated columns
#
# When the ``n`` columns take only ``K`` distinct values, with multiplicities
# ``\mu_1, \dots, \mu_K``, Ryser's formula can be grouped by how many columns of each
# kind are chosen. The cost drops from ``2^n`` terms to ``\prod_k (\mu_k + 1)``. Such
# matrices arise in statistics (order statistics of a few distributions) and in boson
# sampling with several photons in one mode. A ``40×40`` matrix with 4 distinct columns,
# each repeated 10 times, has ``11^4 = 14641`` terms instead of ``2^{40}``:

v = rand(rng, 1:5, 40, 4)
R = repeat(v, 1, 10)
p = MatrixPermanents.plan(BigInt, R)
p.method, p.structure.distinct_columns

#-

timed(() -> permanent(BigInt, R))

# A check on a smaller matrix of the same kind, against the plain Ryser formula:

r = repeat(rand(rng, 1:5, 16, 4), 1, 4)
permanent(BigInt, r) == permanent(BigInt, r; method = :ryser)

# Repeated *rows* work the same way, through the transpose. For nonnegative
# floating-point matrices `:auto` prefers `:multiset_dp`, a variant that adds only
# positive terms and so loses no accuracy to cancellation (see the floating-point
# tutorial).

# ## Bands
#
# A band matrix has its nonzeros near the diagonal: ``a_{ij} = 0`` for ``|i-j| > w``.
# `:frontier` expands the permanent row by row and remembers only which of the
# currently "open" columns (those with nonzeros both above and below the current row)
# are already used. A band of width ``w`` has at most ``2w + 1`` open columns, so the
# work grows linearly with ``n``:

band(n, w) = [abs(i - j) <= w ? rand(rng, 1:3) : 0 for i in 1:n, j in 1:n]
D = band(300, 4)
p = MatrixPermanents.plan(BigInt, D)
p.method, p.structure.frontier_width

#-

timed(() -> permanent(BigInt, D))

# The band does not need to be visible. Shuffling the rows and columns hides it, and
# `:frontier` finds a good row order again (by the Cuthill–McKee ordering, among
# others). The value is unchanged, since permuting rows and columns does not change the
# permanent, and the time stays of the same order:

Dshuffled = D[randperm(rng, 300), randperm(rng, 300)]
permanent(BigInt, Dshuffled) == permanent(BigInt, D)

#-

timed(() -> permanent(BigInt, Dshuffled))

# A second, independent check: the tree-decomposition method below computes the same
# value by a different dynamic programme.

permanent(BigInt, D; method = :treewidth) == permanent(BigInt, D)

# ## Tree-like sparsity
#
# Some sparse matrices have no good row order. An *arrowhead* has a diagonal plus a
# full first row and first column: whatever the order, the first row opens every
# column at once. Its permanent has a closed form: either row 1 takes column 1, and
# then the rest must take the diagonal, or row 1 takes some column ``j``, column 1 is
# taken by row ``j``, and the rest take the diagonal:
#
# ```math
# \operatorname{per}(A) = \prod_{i} d_i + \sum_{j \ge 2} r_j c_j \prod_{i \ne 1, j} d_i,
# ```
#
# with diagonal ``d``, first row ``r`` and first column ``c``.

n = 400
d, r, c = rand(rng, 1:3, n), rand(rng, 1:3, n), rand(rng, 1:3, n)
A = zeros(Int, n, n)
for i in 1:n
    A[i, i] = d[i]
end
A[1, 2:n] .= r[2:n]
A[2:n, 1] .= c[2:n]
closed_form = prod(big.(d)) +
              sum(big(r[j]) * c[j] * prod(big(d[i]) for i in 2:n if i != j) for j in 2:n)
permanent(BigInt, A) == closed_form

# `:frontier` cannot run this matrix:

try
    permanent(BigInt, A; method = :frontier)
catch e
    e
end

# `:auto` chose `:treewidth` instead. It views the matrix as a bipartite graph (rows
# and columns as vertices, nonzeros as edges) and runs a dynamic programme over a *tree
# decomposition* of the graph, whose cost grows exponentially only in the graph's
# treewidth, here 2:

p = MatrixPermanents.plan(BigInt, A)
p.method, p.structure.treewidth

#-

timed(() -> permanent(BigInt, A))

# Random sparse matrices are another case. With three nonzeros per row in random
# columns there is no band: the best row order found still has dozens of open columns,
# while a tree decomposition of width about 20 exists:

S = zeros(80, 80)
for i in 1:80
    S[i, i] = rand(rng)
    for j in rand(rng, 1:80, 2)
        S[i, j] = rand(rng)
    end
end
p = MatrixPermanents.plan(S)
p.method, p.structure.frontier_width, p.structure.treewidth

#-

timed(() -> permanent(S))

# Both dynamic programmes only add products of entries, never subtract, so on
# nonnegative floating-point matrices they lose no accuracy to cancellation.

# ## What `:auto` compares
#
# For each matrix, `:auto` estimates the cost of the dense methods and of each
# structured method that applies, and runs the cheapest. The plan lists the
# comparison; `Inf` means not applicable, or not worth planning because it could not
# win.

MatrixPermanents.plan(BigInt, D)

# The estimates are rough (the dense ones are within about 20%, the structured ones
# within a factor of a few, and often pessimistic), but the alternatives usually differ
# by orders of magnitude. Choosing takes a few milliseconds even for a ``1000×1000``
# matrix, and small matrices skip the search entirely.

# ## Choosing a method yourself
#
# `:auto` is the right choice almost always. Name a method when you want to:
#
# * **reproduce or compare**: e.g. time `:frontier` against `:treewidth`, or check one
#   method against another, as above;
# * **use a semiring** (no subtraction): `:naive`, `:frontier` or `:treewidth` (see the
#   exact-arithmetic tutorial);
# * **skip the search** in a tight loop over many matrices of a known kind.
#
# A named method that cannot run refuses with an `ArgumentError` that says why. The
# dense Gray-code methods need at most 62 columns, `:frontier` at most 64 open columns,
# `:treewidth` tree bags of at most 64 vertices:

try
    permanent(rand(rng, 1:3, 70, 70); method = :treewidth)
catch e
    e
end

# A method that *can* run may still take very long. A dense ``40×40`` matrix is
# accepted by `:glynn`, and would run for about an hour on one thread; ``45×45`` for
# more than a day. Check with `plan` first:

p = MatrixPermanents.plan(rand(rng, 40, 40); method = :glynn)
p.cost * 7.5e-11 / 3600          # rough hours on one thread

# ## Summary
#
# | Structure | Method | Cost grows like |
# |:--|:--|:--|
# | none (dense) | `:glynn`, `:ryser` | ``2^n`` |
# | blocks | product over blocks | the largest block |
# | ``K`` distinct columns, multiplicities ``\mu_k`` | `:multiset`, `:multiset_dp` | ``\prod_k (\mu_k+1)`` |
# | band, or hidden band, width ``w`` | `:frontier` | at most ``n · 2^{2w+1}`` |
# | tree-like (arrowheads, random sparse) | `:treewidth` | ``n · 2^{\text{treewidth}}`` (roughly) |
#
# `:auto` finds all of these by itself; `MatrixPermanents.plan(A)` shows what it found.

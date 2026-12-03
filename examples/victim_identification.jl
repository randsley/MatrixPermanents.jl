# # Forensic genetics: disaster victim identification
#
# After a mass-fatality incident, ``m`` sets of recovered remains must be matched to
# ``n \ge m`` missing persons. DNA comparisons give, for every pair, a likelihood ratio
# ``L_{ij}``: how much more probable the profile of remains ``i`` is if they belong to
# missing person ``j`` than if they belong to someone unrelated. Comparing each pair
# separately ignores that the identifications must be consistent: no person can be
# identified twice. Narahara, Tamaki and Yamada (2013) therefore treated identification
# as an **assignment problem**. With a uniform prior over the one-to-one assignments
# ``\sigma`` of remains to persons, and evidence that factorises over the pairs, the
# posterior of an assignment is proportional to ``\prod_i L_{i\sigma(i)}``. The
# normalising constant is a permanent, and the posterior probability that remains ``i``
# belong to person ``j`` is
#
# ```math
# P_{ij} = \frac{L_{ij}\,\operatorname{per} L^{(i,j)}}{\operatorname{per} L},
# ```
#
# where ``L^{(i,j)}`` deletes row ``i`` and column ``j``. For ``m < n`` these are
# rectangular permanents, sums over the injective maps from remains to persons. Each row
# of ``P`` sums to 1; column ``j`` sums to the probability that person ``j`` is among the
# recovered. Narahara et al. considered square matrices and approximated the permanents
# by a randomised algorithm. Here they are computed exactly.
#
# The factorisation is the model's main assumption. It fails when missing persons are
# related to each other, as is common when families travel together: then the
# likelihood of an assignment must be computed jointly from the pedigree. Vigeland and
# Egeland (2021) do this in the R package `dvir`.

using MatrixPermanents, Random, Printf

dropped(L, i, j) = L[[r for r in axes(L, 1) if r != i], [c for c in axes(L, 2) if c != j]]

function posterior(L::AbstractMatrix)
    Z = permanent(L)
    iszero(Z) && throw(ArgumentError("no assignment is compatible with the data"))
    return [L[i, j] * permanent(dropped(L, i, j)) / Z for i in axes(L, 1), j in axes(L, 2)]
end

# With one row, ``L^{(1,j)}`` has no rows and its permanent is 1, so no special case is
# needed.
#
# ## Exact check
#
# Three remains, four missing persons, small rational likelihood ratios. We compare with
# a sum over all ``4!/1! = 24`` injective maps, enumerated directly:

L = Rational{BigInt}[  4   1  0  1//2
                     1//3  2  5  1
                       0   1  1  3   ]
P = posterior(L)

function injections(m, n)
    m == 0 && return [Int[]]
    return [[s; j] for s in injections(m - 1, n) for j in 1:n if j ∉ s]
end
weights = Dict(s => prod(L[i, s[i]] for i in 1:3) for s in injections(3, 4))
Z = sum(values(weights))
P == [sum(w for (s, w) in weights if s[i] == j; init = 0 // 1) / Z for i in 1:3, j in 1:4]

# The row sums are exactly 1, and the column sums are the probabilities that each person
# is among the recovered:

sum(P; dims = 2), sum(P; dims = 1)

# ## Why the joint view matters
#
# Remains 1 match persons A and B equally well, and C much less. Remains 2 match only B:
# their profile excludes A and C (for example, through an incompatible sex marker or a
# mismatching mitochondrial haplotype).

L = [1000.0 1000.0  1.0
        0.0  100.0  0.0]
posterior(L)

# Taken alone, remains 1 are A or B with probability 1/2 each. Jointly, B is taken by
# remains 2, so remains 1 are A with probability 1000/1001. An exclusion in one row has
# decided an identification in another.
#
# ## Twins
#
# Monozygotic twins share their nuclear DNA, so their columns of ``L`` are identical, and
# no comparison of autosomal markers can tell them apart:

L = [5e6  5e6  0.0  1.0
     5e6  5e6  0.0  1.0
     0.0  0.0  2e5  0.0]
posterior(L)

# Each of the first two remains almost certainly belongs to one of the twins, but to
# each twin with probability 1/2. The model reports this honestly. Deciding which
# twin needs other evidence, such as dental records or fingerprints.
#
# ## An incident with 45 remains and 60 missing persons
#
# A simulated incident: 60 missing persons in families of one to four, of whom 45 are
# recovered. The likelihood ratio of the true person ranges from ``10^3`` (a degraded
# partial profile) to ``10^{15}`` (a full profile). A relative of the true person gives a
# ratio between ``10^{-4}`` and ``10^3``. Unrelated persons are usually excluded
# (``L_{ij} = 0``), and with probability 0.002 they give a small spurious ratio. The
# ratios are rounded to two significant digits, the precision with which they are
# reported, and converted to exact rationals.

function incident(rng; n = 60, m = 45, spurious = 0.002)
    family = Int[]
    while length(family) < n
        append!(family, fill(length(family) + 1, rand(rng, 1:4)))
    end
    truth = randperm(rng, n)[1:m]               # remains i belong to person truth[i]
    L = zeros(Rational{BigInt}, m, n)
    for (i, t) in enumerate(truth), k in 1:n
        e = k == t                  ? 3 + 12rand(rng) :
            family[k] == family[t]  ? -4 + 7rand(rng) :
            rand(rng) < spurious    ? -6 + 6rand(rng) : nothing
        e === nothing || (L[i, k] = rationalize(BigInt, round(10.0^e; sigdigits = 2)))
    end
    return L, truth
end

L, truth = incident(Xoshiro(3));

# The exclusions split the bipartite graph of the nonzeros of ``L`` into independent
# groups of remains and persons. The default `method = :auto` of `permanent` detects
# this and multiplies the permanents of the blocks. The sizes of the blocks
# (remains × persons) are

function blocks(L)
    m, n = size(L)
    label = collect(1:(m + n))
    root(x) = label[x] == x ? x : (label[x] = root(label[x]))
    for i in 1:m, j in 1:n
        iszero(L[i, j]) || (label[root(i)] = root(m + j))
    end
    sizes = Dict{Int, Vector{Int}}()
    for x in 1:(m + n)
        get!(sizes, root(x), [0, 0])[x <= m ? 1 : 2] += 1
    end
    return sort!([Tuple(s) for s in values(sizes)]; rev = true)
end
blocks(L)

# so the largest permanent has 13 rows, not 45. (The block with no remains is a person
# whom every recovered profile excludes.) We compute the exact posteriors, and count the
# identifications with posterior probability at least 0.999:

P = posterior(L)
correct = count(i -> P[i, truth[i]] >= 0.999, eachindex(truth))
wrong = count(>=(0.999), P) - correct
correct, wrong

# For comparison, the pairwise view normalises each row on its own, ``L_{ij} / \sum_k
# L_{ik}``, which is the posterior when each remains are considered alone:

pairwise = L ./ sum(L; dims = 2)
count(i -> pairwise[i, truth[i]] >= 0.999, eachindex(truth))

# The joint posterior identifies more remains, because exclusions propagate: once the
# remains of a family member are attributed, the corresponding ratio no longer competes.
#
# ## Floating-point accuracy
#
# Ryser's and Glynn's formulas are alternating sums. When the entries span many orders
# of magnitude, they can lose digits to cancellation, and the likelihood ratios of a
# DVI problem routinely span twenty. Ratios of full profiles also reach ``10^{20}`` and
# beyond, so the products in the permanent overflow `Float64`:

permanent(fill(1e25, 15, 15))

# Scaling row ``i`` of ``L`` by a positive constant scales the numerator and denominator
# of every ``P_{ij}`` alike, so we divide each row by its largest entry. Columns cannot
# be scaled in the same way when ``m < n``: an assignment uses only ``m`` of the ``n``
# columns, so a column factor does not cancel, and it acts as a prior weight on that
# person.
#
# Scaling does not remove cancellation. Twelve problems with twelve remains, fourteen
# persons, 40% exclusions and ratios between ``10^{-6}`` and ``10^{15}``, each solved
# exactly and in `Float64`:

@printf("%5s  %15s  %15s\n", "seed", "largest error", "row-sum error")
for seed in 1:12
    rng = Xoshiro(seed)
    L = [rand(rng) < 0.4 ? 0 // 1 : rationalize(BigInt, round(10.0^(21rand(rng) - 6); sigdigits = 2))
         for _ in 1:12, _ in 1:14]
    exact = Float64.(posterior(L))
    P64 = posterior(Float64.(L ./ maximum(L; dims = 2)))
    @printf("%5d  %15.0e  %15.0e\n", seed, maximum(abs.(P64 .- exact)),
            maximum(abs.(sum(P64; dims = 2) .- 1)))
end

# Most results are accurate, but a few are wrong in the third decimal, and one in the
# first: after scaling, the permanents are far smaller than the terms of the alternating
# sums that compute them. (The same computation in 256-bit `BigFloat` agrees with the
# exact one.) An error of this size can move an identification across a reporting
# threshold. In these runs the deviation of the row sums of ``P`` from 1 tracked the
# error closely, so it is a cheap warning sign, though not a proof of accuracy. With
# likelihood ratios given to a few significant digits, exact rational arithmetic costs
# little at the block sizes that exclusions usually leave, and it removes the question.
#
# ## References
#
# * M. Narahara, K. Tamaki and R. Yamada, *Application of permanents of square matrices
#   for DNA identification in multiple-fatality cases*, BMC Genet. 14 (2013) 72,
#   [doi:10.1186/1471-2156-14-72](https://doi.org/10.1186/1471-2156-14-72).
# * M. D. Vigeland and T. Egeland, *Joint DNA-based disaster victim identification*,
#   Sci. Rep. 11 (2021) 13661,
#   [doi:10.1038/s41598-021-93071-5](https://doi.org/10.1038/s41598-021-93071-5).

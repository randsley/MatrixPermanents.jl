# # Chemistry: Kekulé structures of benzenoid hydrocarbons
#
# A Kekulé structure of a conjugated hydrocarbon is an assignment of double bonds in
# which every carbon atom has exactly one: a perfect matching of the carbon skeleton.
# The number of Kekulé structures ``K`` is a classical structural index of
# resonance stability in benzenoid hydrocarbons (Cyvin & Gutman 1988).
#
# Benzenoid skeletons are bipartite: colour the atoms alternately black and white, and
# every bond joins a black atom to a white one. If ``A`` is the biadjacency matrix
# (``a_{ij} = 1`` when black atom ``i`` is bonded to white atom ``j``), each perfect
# matching is one permutation with all ``a_{i\sigma(i)} = 1``, so
#
# ```math
# K = \operatorname{per}(A).
# ```
#
# These matrices are large but very sparse: each atom has at most three neighbours, and
# rings are only adjacent to nearby rings. `:auto` recognises this and uses the
# `:frontier` dynamic programme, whose cost grows with the width of the molecule rather
# than its size.

using MatrixPermanents, Printf

# ## Building molecules from rings
#
# A benzenoid is a set of hexagons in the honeycomb lattice. We place the carbon atoms
# at the vertices of the honeycomb, which are the triangles of the dual triangular
# lattice: "up" triangles ``U(i,j)`` (black atoms) and "down" triangles ``D(i,j)``
# (white atoms). The hexagon centred at lattice point ``(i,j)`` has the six atoms
# around that point, and ``U(i,j)`` is bonded to ``D(i,j)``, ``D(i-1,j)`` and
# ``D(i,j-1)``.

hexagon_atoms(i, j) = ([(i, j), (i - 1, j), (i, j - 1)],                  # black
                       [(i - 1, j - 1), (i - 1, j), (i, j - 1)])          # white

function biadjacency(centres)
    black = Set{Tuple{Int, Int}}()
    white = Set{Tuple{Int, Int}}()
    for (i, j) in centres
        b, w = hexagon_atoms(i, j)
        union!(black, b)
        union!(white, w)
    end
    black, white = sort!(collect(black)), sort!(collect(white))
    col = Dict(w => k for (k, w) in enumerate(white))
    A = zeros(Int, length(black), length(white))
    for (r, (i, j)) in enumerate(black), w in ((i, j), (i - 1, j), (i, j - 1))
        haskey(col, w) && (A[r, col[w]] = 1)
    end
    return A
end

kekule(centres) = (A = biadjacency(centres); size(A, 1) == size(A, 2) ? permanent(BigInt, A) : big(0))

# ## Small molecules
#
# The counts below are the textbook values (Cyvin & Gutman 1988).

molecules = [
    ("benzene", [(0, 0)], 2),
    ("naphthalene", [(0, 0), (1, 0)], 3),
    ("anthracene", [(0, 0), (1, 0), (2, 0)], 4),
    ("phenanthrene", [(0, 0), (1, 0), (1, 1)], 5),
    ("pyrene", [(0, 0), (1, 0), (0, 1), (1, 1)], 6),
    ("chrysene", [(0, 0), (1, 0), (1, 1), (2, 1)], 8),
    ("triphenylene", [(0, 0), (1, 0), (-1, 1), (0, -1)], 9),
    ("coronene", [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)], 20),
]
for (name, centres, known) in molecules
    A = biadjacency(centres)
    K = kekule(centres)
    @printf("%-13s C%-3d K = %-3d (known %d) %s\n", name, 2size(A, 1), K, known, K == known ? "✓" : "✗")
end

# ## Large benzenoids and closed formulas
#
# Two families have closed formulas, which make good tests at sizes far beyond hand
# counting.
#
# * **Parallelograms** ``L(m,n)``, ``m`` rows of ``n`` linearly fused rings, have
#   ``K = \binom{m+n}{m}``.
# * **Hexagons** ``H(a,b,c)`` with sides of ``a, b, c`` rings: their Kekulé structures
#   correspond to lozenge tilings of a hexagon, i.e. plane partitions in an
#   ``a\times b\times c`` box, counted by MacMahon's formula
#   ```math
#   K = \prod_{i=1}^{a}\prod_{j=1}^{b}\prod_{k=1}^{c} \frac{i+j+k-1}{i+j+k-2}.
#   ```

macmahon(a, b, c) = prod(big(i + j + k - 1) // big(i + j + k - 2) for i in 1:a, j in 1:b, k in 1:c)
hexagon(a, b, c) = [(i, j) for i in -(c - 1):(a - 1), j in 0:(b + c - 2) if 0 <= i + j <= a + b - 2]
parallelogram(m, n) = [(i, j) for i in 0:(m - 1), j in 0:(n - 1)]

for (a, b, c) in ((3, 3, 3), (4, 4, 4), (6, 6, 6), (5, 7, 9))
    A = biadjacency(hexagon(a, b, c))
    t = @elapsed K = permanent(BigInt, A)
    @printf("H(%d,%d,%d): %3d rings, %3d×%-3d matrix, K = %-17d MacMahon %s  %.3f s\n",
            a, b, c, length(hexagon(a, b, c)), size(A)..., K, K == macmahon(a, b, c) ? "✓" : "✗", t)
end
for (m, n) in ((3, 20), (4, 30), (6, 40))
    A = biadjacency(parallelogram(m, n))
    t = @elapsed K = permanent(BigInt, A)
    @printf("L(%d,%d):  %3d×%-3d matrix, K = %-9d binomial %s  %.3f s\n",
            m, n, size(A)..., K, K == binomial(big(m + n), m) ? "✓" : "✗", t)
end

# A 143×143 permanent would take about ``2^{142}`` operations with Ryser's formula. The
# frontier method keeps only the states of the atoms on the boundary between processed
# and unprocessed rows, so these take milliseconds. Asking for it explicitly gives the
# same count:

permanent(BigInt, biadjacency(hexagon(5, 7, 9)); method = :frontier)

# ## References
#
# * S. J. Cyvin and I. Gutman, *Kekulé Structures in Benzenoid Hydrocarbons*, Lecture
#   Notes in Chemistry 46, Springer (1988), [doi:10.1007/978-3-662-00892-8](https://doi.org/10.1007/978-3-662-00892-8).
# * P. A. MacMahon, *Combinatory Analysis*, vol. 2, Cambridge University Press (1916)
#   (plane partitions in a box).

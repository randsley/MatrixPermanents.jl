# # Statistical physics: dimer coverings and domino tilings
#
# The dimer model places hard-core "dimers" on the edges of a lattice so that every
# site is covered exactly once. On a square grid, dimer coverings are domino tilings of
# a rectangle, and their number gives the entropy of the close-packed dimer system, a
# model for adsorbed diatomic molecules and the starting point of exactly solvable
# lattice models.
#
# The square grid is bipartite (colour it like a chessboard), so a dimer covering is a
# perfect matching between black and white squares, and with ``A`` the black–white
# adjacency matrix,
#
# ```math
# T(m,n) = \operatorname{per}(A).
# ```
#
# Kasteleyn (1961) and Temperley & Fisher (1961) found the closed form
#
# ```math
# T(m,n) = \prod_{j=1}^{\lceil m/2\rceil}\prod_{k=1}^{\lceil n/2\rceil}
# \Bigl(4\cos^2\frac{\pi j}{m+1} + 4\cos^2\frac{\pi k}{n+1}\Bigr),
# ```
#
# which we use as an independent check. The permanent computation needs no such
# formula: it applies just as well to grids with holes, other lattices or weighted
# dimers, where no product formula exists.

using MatrixPermanents, Printf

# Number the squares along the longer side, so that the rows of ``A`` sweep the grid
# column by column. The adjacency matrix is then banded, with bandwidth about the
# shorter side, and `:auto` uses the `:frontier` dynamic programme, whose cost is
# linear in the length of the strip.

function grid_biadjacency(m, n; holes = Set{Tuple{Int, Int}}())
    cells = [(i, j) for j in 1:n for i in 1:m if (i, j) ∉ holes]
    black = [c for c in cells if iseven(sum(c))]
    white = [c for c in cells if isodd(sum(c))]
    col = Dict(w => k for (k, w) in enumerate(white))
    A = zeros(Int, length(black), length(white))
    for (r, (i, j)) in enumerate(black), (di, dj) in ((1, 0), (-1, 0), (0, 1), (0, -1))
        w = (i + di, j + dj)
        haskey(col, w) && (A[r, col[w]] = 1)
    end
    return A
end

kasteleyn(m, n) = setprecision(BigFloat, 2048) do
    round(BigInt, prod(4cospi(big(j) / (m + 1))^2 + 4cospi(big(k) / (n + 1))^2
                       for j in 1:cld(m, 2), k in 1:cld(n, 2)))
end

# ## The chessboard and beyond

for (m, n) in ((2, 10), (4, 4), (8, 8), (10, 10), (12, 12), (8, 60), (6, 200))
    A = grid_biadjacency(m, n)
    t = @elapsed T = permanent(BigInt, A)
    s = string(T)
    @printf("%2d×%-3d grid: %3d×%-3d matrix, T = %s%s  Kasteleyn %s  %.3f s\n", m, n, size(A)...,
            first(s, 24), length(s) > 24 ? "… ($(length(s)) digits)" : "", T == kasteleyn(m, n) ? "✓" : "✗", t)
end

# The 8×8 chessboard has 12,988,816 domino tilings.
#
# ## Entropy per dimer
#
# The number of tilings grows like ``e^{2 G mn/\pi}``, where ``G`` is Catalan's constant
# (Kasteleyn 1961), so ``\log T(m,n)/(mn)`` tends to ``G/\pi \approx 0.29156``. On long
# strips the boundary correction is visible but shrinks as the width grows.

for m in (4, 8, 12, 16)
    n = 200
    T = permanent(BigInt, grid_biadjacency(m, n))
    @printf("width %2d: log T / (mn) = %.5f\n", m, log(T) / (m * n))
end
@printf("G/π      =               %.5f\n", Base.MathConstants.catalan / π)

# ## Grids with holes
#
# Removing squares breaks the product formula but not the permanent. A 10×10 board with
# two opposite corners removed has no tiling at all (the two corners have the same
# colour, so the counts of black and white squares differ). Removing one black and one
# white square leaves a board that can be tiled, and the permanent counts the tilings.

A = grid_biadjacency(10, 10; holes = Set([(1, 1), (10, 10)]))
size(A)
#-
A = grid_biadjacency(10, 10; holes = Set([(1, 1), (5, 6)]))
permanent(BigInt, A)

# ## References
#
# * P. W. Kasteleyn, *The statistics of dimers on a lattice: I. The number of dimer
#   arrangements on a quadratic lattice*, Physica 27 (1961) 1209–1225,
#   [doi:10.1016/0031-8914(61)90063-5](https://doi.org/10.1016/0031-8914(61)90063-5).
# * H. N. V. Temperley and M. E. Fisher, *Dimer problem in statistical mechanics — an
#   exact result*, Phil. Mag. 6 (1961) 1061–1063,
#   [doi:10.1080/14786436108243366](https://doi.org/10.1080/14786436108243366).

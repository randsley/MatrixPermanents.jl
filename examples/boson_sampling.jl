# # Boson sampling: photon-counting probabilities
#
# In a linear-optical interferometer with ``M`` modes, described by an ``M\times M``
# unitary ``U``, ``n`` indistinguishable photons enter in the occupation pattern
# ``s = (s_1,\dots,s_M)`` and are detected in the pattern ``t``. The probability of that
# outcome is a permanent (Aaronson & Arkhipov 2013):
#
# ```math
# P(s \to t) = \frac{\bigl|\operatorname{per}(U_{T,S})\bigr|^2}{\prod_k s_k!\,\prod_k t_k!},
# ```
#
# where ``U_{T,S}`` is the ``n\times n`` matrix that takes row ``i`` of ``U`` ``t_i``
# times and column ``j`` ``s_j`` times. For *distinguishable* particles (no quantum
# interference) the probability is instead ``\operatorname{per}(|U_{T,S}|^2)/\prod_k t_k!``,
# the permanent of a nonnegative matrix. Computing such probabilities is the classical
# side of every boson-sampling experiment: validating devices, comparing with
# distinguishable-particle models, and simulating small instances.
#
# This example checks the formula on the Hong–Ou–Mandel effect and on a full output
# distribution, then computes probabilities at experimental sizes.

using MatrixPermanents, LinearAlgebra, Random, Printf

# A Haar-random unitary: the QR decomposition of a complex Gaussian matrix, with the
# phases of ``R``'s diagonal moved into ``Q`` (Mezzadri 2007).

function haar_unitary(rng, M)
    F = qr(randn(rng, ComplexF64, M, M))
    d = diag(F.R)
    return Matrix(F.Q) .* transpose(d ./ abs.(d))
end

# Occupation patterns become lists of modes, with repetition.

modes(occ) = reduce(vcat, [fill(k, c) for (k, c) in enumerate(occ)]; init = Int[])

boson_prob(U, s, t) =
    abs2(permanent(U[modes(t), modes(s)])) / (prod(factorial, s) * prod(factorial, t))

distinguishable_prob(U, s, t) =
    permanent(abs2.(U[modes(t), modes(s)])) / prod(factorial, t)

# ## Hong–Ou–Mandel dip
#
# Two photons enter the two ports of a balanced beam splitter. Bosons never leave
# through different ports (Hong, Ou & Mandel 1987): the two paths to a coincidence
# cancel, because the permanent of the beam-splitter matrix is zero. Distinguishable
# particles leave through different ports half of the time.

B = [1 1; 1 -1] / sqrt(2)
@printf("bosons:          P(1,1) = %.3f   P(2,0) = %.3f\n",
        boson_prob(B, [1, 1], [1, 1]), boson_prob(B, [1, 1], [2, 0]))
@printf("distinguishable: P(1,1) = %.3f   P(2,0) = %.3f\n",
        distinguishable_prob(B, [1, 1], [1, 1]), distinguishable_prob(B, [1, 1], [2, 0]))

# ## A complete output distribution
#
# Three photons in six modes, one in each of the first three. The output patterns are
# all occupation vectors with three photons, including bunched ones such as
# ``(2,1,0,0,0,0)`` (repeated rows of ``U_{T,S}``). Both distributions sum to one.

rng = Xoshiro(1)
U = haar_unitary(rng, 6)
s = [1, 1, 1, 0, 0, 0]
outputs = [collect(t) for t in Iterators.product(ntuple(_ -> 0:3, 6)...) if sum(t) == 3]
pb = [boson_prob(U, s, t) for t in outputs]
pd = [distinguishable_prob(U, s, t) for t in outputs]
@printf("%d patterns; Σ P = %.15f (bosons), %.15f (distinguishable)\n",
        length(outputs), sum(pb), sum(pd))

# Bosons bunch: the probability that two or more photons share a mode is higher than
# for distinguishable particles, a standard signature used to validate experiments.

bunched = [maximum(t) > 1 for t in outputs]
@printf("P(bunched): bosons %.3f, distinguishable %.3f\n", sum(pb[bunched]), sum(pd[bunched]))

# ## Experimental sizes
#
# Boson-sampling experiments typically use ``M \approx n^2`` modes, so that most
# outputs have no collisions and ``U_{T,S}`` is an ``n\times n`` submatrix of ``U``.
# Each probability is one dense complex permanent (Glynn's formula, ``2^{n-1}`` terms,
# multithreaded).

for n in (16, 20, 24)
    V = haar_unitary(Xoshiro(n), n^2)
    A = V[1:n, 1:n]
    permanent(A)                                  # compile
    t = @elapsed p = abs2(permanent(A))
    @printf("n = %2d photons, M = %3d modes: P = %.3e  (%.1f ms)\n", n, n^2, p, 1000t)
end

# ## Several photons per input mode
#
# Sources that put two photons into each of ``k`` input modes give ``U_{T,S}`` with
# every column repeated twice. `:auto` detects the repetition and sums over the
# ``\prod_k(\mu_k+1) = 3^k`` multiplicity patterns instead of ``2^{n-1}`` sign vectors.

for k in (10, 14, 16)
    n = 2k
    V = haar_unitary(Xoshiro(k), 4n)
    A = V[1:n, repeat(1:k, inner = 2)]            # rows: collision-free outputs
    permanent(A)
    t = @elapsed a = permanent(A)
    @printf("%d photons, 2 per input mode: %.3e  (%.1f ms)\n", n, abs2(a) / 2^k, 1000t)
end

# ## References
#
# * S. Aaronson and A. Arkhipov, *The computational complexity of linear optics*,
#   Theory of Computing 9 (2013) 143–252, [doi:10.4086/toc.2013.v009a004](https://doi.org/10.4086/toc.2013.v009a004).
# * C. K. Hong, Z. Y. Ou and L. Mandel, *Measurement of subpicosecond time intervals
#   between two photons by interference*, Phys. Rev. Lett. 59 (1987) 2044–2046,
#   [doi:10.1103/PhysRevLett.59.2044](https://doi.org/10.1103/PhysRevLett.59.2044).
# * F. Mezzadri, *How to generate random matrices from the classical compact groups*,
#   Notices AMS 54 (2007) 592–604, [arXiv:math-ph/0609050](https://arxiv.org/abs/math-ph/0609050).

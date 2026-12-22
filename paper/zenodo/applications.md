# Applications

The documentation contains five worked examples, also distributed as executed Jupyter
notebooks in `examples/notebooks`. Each one checks its results against an independent
source.

**Boson sampling.** For $n$ photons entering an interferometer $U$ in the occupation
pattern $s$ and detected in $t$, the probability is
$|\operatorname{per}(U_{T,S})|^2 / (\prod_k s_k!\,\prod_k t_k!)$ [@AaronsonArkhipov2013],
and for distinguishable particles $\operatorname{per}(|U_{T,S}|^2)/\prod_k t_k!$. The
example reproduces the Hong–Ou–Mandel dip [@HongOuMandel1987]. It checks that a complete
three-photon output distribution sums to one for both models, and that bosons bunch more
often (0.59 against 0.32). It then computes probabilities at experimental sizes: 24
photons in 576 modes take 86 ms, and 32 photons entering two per mode take 0.7 s through
the `:multiset` series (2 threads, Apple M1).

**Kekulé structures.** The number of Kekulé structures of a benzenoid hydrocarbon is the
number of perfect matchings of its carbon skeleton, the permanent of a sparse 0/1
biadjacency matrix [@CyvinGutman1988]. The textbook values from benzene (2) to coronene
(20) are reproduced. So are MacMahon's formula for hexagon-shaped benzenoids, up to
$H(5,7,9)$ with 123 rings and a $143\times 143$ matrix (35 ms), and the binomial counts of
parallelogram benzenoids. `:auto` chooses the `:frontier` method, whose cost depends on
the width of the molecule rather than its size.

**Dimer coverings.** Domino tilings of an $m\times n$ grid are perfect matchings of the
grid graph. The permanents agree with the product formula for these counts
[@Kasteleyn1961; @TemperleyFisher1961] up to a $6\times 200$ strip, a
$600\times 600$ matrix with a 141-digit permanent, computed in 57 ms. The entropy per
site approaches $G/\pi$ as the strip widens. Grids with holes, for which no product
formula exists, are handled the same way.

**Order statistics.** For independent, non-identically distributed $X_1,\dots,X_n$ with
distribution functions $F_k$, @BapatBeg1989 write
$P(X_{(r)} \le x) = \sum_{i \ge r} \operatorname{per}(M_i)/(i!\,(n-i)!)$. Here $M_i$
repeats the column $(F_k(x))_k$ $i$ times and $(1-F_k(x))_k$ $n-i$ times, and joint
densities of several order statistics have the same form with more column classes. The
example checks the i.i.d. binomial case exactly in rational arithmetic, and checks
heterogeneous exponential lifetimes and a joint density against Monte Carlo. It also
shows why the cancellation-free method matters. Each term equals the Poisson-binomial
probability of exactly $i$ events, which gives an independent reference evaluated in
256-bit arithmetic. The relative errors of the middle term ($i = n/2$, entries rescaled
to stay within `Float64` range) are:

| $n$ | 20 | 40 | 60 | 80 | 100 | 200 | 400 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| `:multiset` (Glynn) | 1e-13 | 1e-10 | 8e-6 | 2e-2 | 5e1 | 4e20 | 1e61 |
| `:multiset_dp` | 7e-15 | 2e-15 | 1e-14 | 9e-15 | 1e-14 | 2e-13 | 2e-13 |

The alternating series has lost all accuracy by $n = 100$, while the dynamic programme
stays within a few hundred units in the last place. `permanent(M)` selects it
automatically for nonnegative floating-point matrices with repeated columns.

**Disaster victim identification.** After a mass-fatality incident, $m$ sets of remains
are matched to $n \ge m$ missing persons from DNA likelihood ratios $L_{ij}$. Treating
identification as an assignment problem [@Narahara2013], the posterior probability that
remains $i$ belong to person $j$ is $L_{ij}\operatorname{per}L^{(i,j)}/\operatorname{per}L$,
a ratio of rectangular permanents. The example checks the posteriors exactly against a
sum over all injective maps. In a simulated incident with 45 remains and 60 missing
persons, the exclusions split $L$ into independent blocks, the largest $13\times 15$,
which `:auto` detects; exact rational posteriors identify 44 remains at probability
0.999 or more, all correctly, against 42 when each remains are considered alone. In
`Float64`, rectangular likelihood matrices whose ratios span twenty orders of magnitude
can lose digits to cancellation (one of twelve test problems is wrong in the first
decimal), which is why the example computes exactly.


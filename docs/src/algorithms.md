# Algorithms

Throughout, ``A`` is ``m × n`` with ``m ≤ n``. Taller matrices are transposed, since
``\operatorname{per}(A) = \operatorname{per}(A^{\mathsf T})``. Rows are indexed by ``i``
and columns by ``j``.

## One Gray-code engine

Ryser's formula [Ryser1963](@cite), the Nijenhuis–Wilf formula [NijenhuisWilf1978](@cite)
and Glynn's formula [Balasubramanian1980, BaxFranklin1996, Glynn2010](@cite), square or rectangular,
are all instances of one sum over the binary reflected Gray code
``g_k = k ⊻ (k ≫ 1)``:

```math
S = \sum_{k=0}^{2^b-1} w\bigl(|g_k|\bigr) \prod_{i=1}^{m} v_i(g_k),
\qquad v(g) = v^{0} + \sum_{j \in g} D_{:,j}.
```

Here ``|g|`` is the popcount, and ``w`` is a weight that depends only on it. Consecutive
codes differ in bit `trailing_zeros(k)`, so each term costs one column update of ``v``
and one ``m``-fold product. The two are fused into a single pass over ``v``, with no
allocation. Each formula supplies ``(v^0, D, w, b)`` and a final normalisation:

| formula | ``v^0`` | ``D_{:,j}`` | ``w(c)`` | ``b`` | normalisation |
|:--|:--|:--|:--|:--|:--|
| Ryser, square | ``0`` | ``a_{:,j}`` | ``(-1)^c`` | ``n`` | ``(-1)^n S`` |
| Ryser, rectangular | ``0`` | ``a_{:,j}`` | ``(-1)^{m-c}\binom{n-c}{m-c}`` for ``c ≤ m``, else ``0`` | ``n`` | ``S`` |
| Nijenhuis–Wilf | ``a_{:,n} - \tfrac12 \sum_j a_{:,j}`` | ``a_{:,j}``, ``j<n`` | ``(-1)^c`` | ``n-1`` | ``2(-1)^{n-1} S`` |
| Glynn, square | ``\sum_j a_{:,j}`` | ``-2a_{:,j}``, ``j<n`` | ``(-1)^c`` | ``n-1`` | ``S / 2^{n-1}`` |
| Glynn, rectangular | ``\sum_j a_{:,j}`` | ``-2a_{:,j}``, ``j<n`` | ``(-1)^c (n-2c)^{n-m}`` | ``n-1`` | ``S / (2^{n-1}(n-m)!)`` |

Terms with ``w(c) = 0`` skip the product. For rectangular Ryser, that is every subset
larger than ``m``.

### Rectangular Ryser

Let ``f(S) = \prod_i \sum_{j∈S} a_{ij}``, the weighted count of all maps ``[m] → S``.
Möbius inversion over the image of the map gives the weighted count of maps onto exactly
``T`` as ``\sum_{S⊆T} (-1)^{|T|-|S|} f(S)``. A map with image of size ``m`` is injective,
so summing over ``|T| = m`` gives

```math
\operatorname{per}(A) = \sum_{|S| ≤ m} (-1)^{m-|S|} \binom{n-|S|}{m-|S|} f(S)
```

([Ryser1963](@citet); see also [Masschelein2025; eq. 6](@citet)).

### Rectangular Glynn

[Masschelein2025](@citet) pad ``A`` with ``n-m`` rows of ones to an ``n × n``
matrix ``A'``. Then ``\operatorname{per}(A') = (n-m)!\,\operatorname{per}(A)``, because
each injective map ``[m] ↪ [n]`` extends to ``(n-m)!`` permutations. They then apply
Glynn's formula to ``A'``, at O(n) per term. Here the signs ``δ`` act on the *columns*
instead. Each padding row then contributes the same factor
``\sum_j δ_j = n - 2c``, where ``c`` is the number of ``δ_j = -1``. The whole padding
collapses into the popcount weight ``(n-2c)^{n-m}``, and each term costs O(m). As in the
square case, the summand is invariant under ``δ ↦ -δ``, so ``δ_n = +1`` is fixed.

**Accuracy.** Masschelein et al. report that padded Glynn loses precision on the identity
matrix. For random matrices it is the *more* accurate of the two rectangular formulas.
Maximum relative error over 3 random `randn` matrices, Float64, against a 256-bit
reference:

| shape | rectangular Ryser | rectangular Glynn |
|:--|:--|:--|
| 6×18  | 4.7e-12 | 3.8e-13 |
| 12×20 | 1.3e-10 | 1.9e-12 |
| 16×20 | 9.5e-11 | 7.6e-14 |
| 4×22  | 5.2e-12 | 1.2e-11 |
| 2×24  | 5.2e-12 | 3.6e-11 |

Glynn is slightly worse only for very thin matrices, and those are cheaper by the naive
method anyway. `:auto` therefore considers both formulas.

## Exact integer arithmetic

Write ``r_i = \sum_j |a_{ij}|``. Before running anything, an a priori bound
``B ≥ |\operatorname{per}(A)|`` is computed. It is the smallest of:

* the row-sum bound ``\prod_i r_i``, and for square ``A`` the column-sum bound;
* for square ``A``, the Carlen–Lieb–Loss bound [CarlenLiebLoss2006](@cite)
  ``\frac{n!}{n^{n/2}} \prod_i \lVert a_{i,:}\rVert_2`` and its column analogue. This
  is exact for the all-ones matrix.

Machine integers wrap modulo ``2^w``, and reduction mod ``2^w`` is a ring homomorphism.
A wrapped evaluation of the series therefore yields the true ``S`` modulo ``2^w``, whatever
the intermediate overflows. For Glynn, ``S = 2^{k} o \operatorname{per}(A)``, with
``k = n-1+v_2((n-m)!)`` and ``o`` the odd part of ``(n-m)!``. An arithmetic shift by
``k``, multiplication by ``o^{-1} \bmod 2^w`` (Newton–Hensel iteration) and sign
extension recover ``\operatorname{per}(A)`` exactly whenever ``B < 2^{w-k-1}``. Ryser and
the naive method need only ``B < 2^{w-1}``. The narrowest accumulator is chosen per
method:

1. wrapping `Int64`;
2. wrapping `Int128`. When every ``r_i`` is small (e.g. 0/1 matrices), the *split-word*
   kernel is used instead: rows are distributed over four lanes with
   ``\prod_{i∈\text{lane}} r_i < 2^{63}``, by longest-processing-time assignment. Each
   lane's product is formed exactly in `Int64`, and the four lane products are combined
   with two widening multiplies. This runs four independent one-cycle multiply chains
   instead of one serial chain of 128-bit multiplies, about 2.3× faster;
3. multi-modular arithmetic (below) for anything wider. In-place GMP `BigInt`
   arithmetic through `Base.GMP.MPZ` remains only as a fallback for bounds beyond the
   prime table, ``B > 2^{126\,900}``.

`:auto` weighs the cost of each method by the relative cost of its accumulator width.
For example, ``2^n``-term Ryser in `Int64` can beat ``2^{n-1}``-term Glynn in `Int128`.

### Multi-modular arithmetic and the Chinese remainder theorem

Every formula is a polynomial identity over ``\mathbb{Z}``, apart from Glynn's final
division by ``2^{n-1}(n-m)!``, which is invertible modulo any prime ``p > n``. So
``\operatorname{per}(A) \bmod p`` comes from running the same Gray-code series in
``\mathbb{F}_p`` and multiplying by the inverse of the normalisation. With primes
``p_1, …, p_K`` whose product ``M`` exceeds ``2B``, the residues determine
``\operatorname{per}(A)`` uniquely in ``(-M/2, M/2]``. Garner's algorithm [Garner1959](@cite) recovers it.

* **Primes.** The 4096 largest primes ``p \equiv 1 \pmod 4`` below ``2^{31}``, found
  at precompile time by a deterministic Miller–Rabin test with bases 2, 7 and 61
  (correct below ``4.7 \cdot 10^9`` [Jaeschke1993](@cite)).
* **Arithmetic.** Montgomery form [Montgomery1985](@cite) with ``R = 2^{32}``: a product is one widening
  ``32 × 32`` multiply, one low multiply and one multiply-add, followed by one unsigned
  `min`. Additions and subtractions also use a single `min` against the wrapped
  candidate, so there are no branches. Residues of all primes are stored contiguously
  (lane index innermost), so each step of the series is a short loop of independent
  32-bit operations. LLVM vectorises it, four lanes per NEON register on AArch64. ``K``
  is rounded up to a multiple of four so the loops have no scalar tail.
* **Gaussian integers.** Because ``p \equiv 1 \pmod 4``, ``\mathbb{F}_p`` contains
  ``ι = \sqrt{-1}``. Each prime gets two lanes, one for each embedding
  ``i \mapsto \pm ι``. From ``P_\pm = \operatorname{re} \pm ι\,\operatorname{im}``,
  ``\operatorname{re} = (P_+ + P_-)/2`` and ``\operatorname{im} = (P_+ - P_-)/(2ι)``.
* **Cost.** About one cycle per lane per row on an Apple M1, i.e. ``O(m K)`` per term
  with ``K ≈ \log_2(2B)/31``. GMP's cost per term is also quadratic in the operand size,
  but with much larger constants and per-call overheads. On 20×20 matrices the modular
  kernel is 1.7–3.6× faster than the in-place GMP kernel for entries of 1 to 256 bits.
  It also parallelises across primes as well as across Gray-code blocks, and it maps
  directly onto 32-bit GPU arithmetic.

### An independent cross-check: the DFT formula

`method = :dft` implements the discrete-Fourier formula of
[Fonollosa (2026, *Ryser, Glynn, and the discrete Fourier transform*)](@cite Fonollosa2026a). The
coefficient of ``x_0 \cdots x_{n-1}`` in ``\prod_i \sum_j a_{ij} x_j`` is the
permanent. With ``x_j = z^{2^j}``, it is the coefficient of ``z^{2^n-1}``, and a
length-``N = 2^n`` discrete Fourier transform reads it off:

```math
\operatorname{per}(A) = \frac{1}{N} \sum_{r=0}^{N-1} \omega^{r}
\prod_{i=1}^{n} \sum_{j=0}^{n-1} a_{ij}\, \omega^{2^j r},
\qquad \operatorname{ord}(\omega) = N .
```

No other multiset of ``n`` powers of two sums to ``2^n - 1`` modulo ``2^n``: such a sum
is at most ``n 2^{n-1} < 2^{n+1} - 1``, and the binary expansion is the unique
representation with the fewest terms. So no other monomial aliases onto the target.
[Fonollosa (2026, *Minimum modulus for the unique multiset-sum problem*)](@cite Fonollosa2026b) shows that ``2^n - 2^{\lfloor \log_2 n\rfloor}`` is the smallest valid
length for this exponent family. The implementation keeps ``N = 2^n``, because of the
bit structure used next.

The coordinate ``\omega^{2^j r}`` depends only on bits ``0 … n-1-j`` of ``r``. Points
are visited in Gray-code order with Gray bit ``b`` driving bit ``n-1-b`` of ``r``, so
frequent flips touch few coordinates: ``b + 1`` of them, two on average. Each changed
coordinate is a rank-one update of the row sums. The method runs in ``\mathbb{F}_p``
for primes ``p \equiv 1 \pmod{2^n}`` with the modular kernel's arithmetic, then CRT. A
rectangular ``A`` is padded with rows of ones, whose common row sum is tracked
separately. At about ``3m`` modular operations per point over ``2^n`` points, it costs
roughly five times as much as Glynn (measured: 8× at ``n = 20``). Its value is that it
shares no algebra with Ryser or Glynn, so agreement between them is a strong
end-to-end check. The test suite compares it with the definition for every shape up to
9×9.

**Overflow policy.** The computation never overflows. The exact permanent is converted
to the result type `promote_type(T, Int)` with a range check. If it does not fit, an
`OverflowError` is raised with a hint to call `permanent(BigInt, A)`. A wrapped value is
never returned.

**Rationals.** Row ``i`` is multiplied by the lcm ``d_i`` of its denominators. Then
``\operatorname{per}(A) = \operatorname{per}(\operatorname{diag}(d) A) / \prod_i d_i``,
and the integer permanent goes through the pipeline above, so it uses machine words
whenever the bound allows.

## Structured matrices

The methods above cost ``2^{n-1}`` terms or more whatever the entries. Three
techniques exploit structure instead. All three use only ring operations, so they are
exact in the wrapping `Int64`/`Int128` tiers (and in `BigInt` beyond 128 bits) exactly
like Ryser. `:auto` considers them when the best dense method would cost more than
`STRUCTURE_MIN_COST` (about 75 µs on the M1), so that the O(mn) analysis never
dominates a small call.

### Block decomposition

Make a bipartite graph with the rows and columns as vertices and an edge for every
nonzero ``a_{ij}``. An injective map ``\sigma`` with a nonzero product maps every row
to a column of the same connected component. If some component has more rows than
columns, the permanent is therefore zero. Otherwise it is the product of the
permanents of the components' submatrices (rectangular ones included; columns outside
every component are never used). `:auto` finds the components by union–find. It
computes each factor separately, in `BigInt` for integer inputs, so a huge factor
cannot overflow when another factor is zero, and range-checks the product once.
`Float16` and `Float32` factors are multiplied in `Float64`. If a factor or a partial
product leaves the range of `Float64`, the factors are multiplied again with their binary
exponents kept apart, so the product overflows or underflows only if the permanent does.

### Fine Dulmage–Mendelsohn decomposition (square matrices)

Connected components miss a common case. For ``I + \lambda A``, with ``A`` the
adjacency matrix of a directed network, one edge between two strongly connected parts
of the network keeps the bipartite graph connected, so the whole matrix would be one
component. Its permanent still factorises.

For a square matrix with a zero entry, `:auto` first looks for a perfect matching
``M`` of the bipartite graph of nonzeros, by the algorithm of
[HopcroftKarp1973](@citet) in ``O(\mathrm{nnz}\sqrt{n})``. If there is none,
every term of the permanent has a zero factor, and the result is zero, exactly and
without running any kernel; `plan` names a set of rows that violates Hall's condition
(the rows reached from an unmatched row by alternating paths, whose nonzeros lie in one
column fewer).

With ``M``, form the digraph on the rows with an arc ``i \to i'`` whenever
``a_{i,M(i')} \neq 0``, ``i \ne i'``. An entry ``a_{i,M(i')}`` lies on some
perfect matching if and only if ``i`` and ``i'`` are in the same strongly connected
component [DulmageMendelsohn1958](@cite): a directed cycle through the arc exchanges
``M`` for another perfect matching that uses the entry, and an arc between components
lies on no cycle. Ordered topologically, the components ``R_k`` make the matrix block
triangular, so

```math
\operatorname{per}(A) = \prod_k \operatorname{per}\bigl(A[R_k, M(R_k)]\bigr),
```

and the entries outside the diagonal blocks, which lie on no perfect matching, drop
out. Each block is fully indecomposable and gets its own method choice, as a connected
component does. The components come from Tarjan's algorithm [Tarjan1972](@cite), run
with an explicit stack, so a long chain of components cannot overflow the call stack.
Both steps use only `iszero`, so they apply to every element type, semirings included.

A directed acyclic network gives ``n`` blocks of size 1 and
``\operatorname{per}(I + \lambda A) = 1`` for every ``\lambda``. The decomposition is
used only under `:auto`; explicit methods see the whole matrix. Rectangular matrices
use the connected components above.

### Repeated columns or rows: `:multiset`

Group the ``n`` columns into ``K`` classes of identical columns
``c_1, \dots, c_K`` with multiplicities ``\mu_1, \dots, \mu_K``. In Ryser's formula
the summand ``\prod_i \sum_{j\in S} a_{ij}`` depends on ``S`` only through the numbers
``s_k = |S \cap \text{class } k|``, and ``\prod_k \binom{\mu_k}{s_k}`` subsets share
the same ``s``. Hence

```math
\operatorname{per}(A) = \sum_{0\le s_k\le\mu_k} w\Bigl(\sum_k s_k\Bigr)
\prod_k \binom{\mu_k}{s_k} \prod_{i=1}^m \sum_{k} s_k\, c_{k,i},
```

with the Ryser weight ``w(t) = (-1)^{n-t}`` (square) or
``(-1)^{m-t}\binom{n-t}{m-t}`` (rectangular). There are ``\prod_k(\mu_k+1)`` terms
instead of ``2^n``. [Morse2024](@citet) use the same grouping, in Glynn form, for
repeated photon modes in boson sampling. Repeated rows of a square matrix are repeated columns of
``A^{\mathsf T}``; the orientation with fewer terms is used.

The terms are visited in the reflected mixed-radix Gray code [Knuth2011; Algorithm H](@cite), in
which each step changes one ``s_k`` by ±1. The row sums change by ``\pm c_k`` in
O(m), exactly as in the binary Gray-code engine. The binomial weight is the product
over the classes with ``\mu_k > 1``. As in the dense engine, the highest-multiplicity
digits are enumerated outside as independent blocks, giving deterministic
multithreading.

Exact results within 128 bits use wrapping `Int64`/`Int128`. Wider ones use the
multi-modular lanes of the dense engine. The Ryser form is division-free, so the
class columns, binomials and weights are reduced modulo each prime and the series is
summed lane-wise, with the step control shared by all lanes. The binomial product is
carried along the walk: a step ``s_k \to s_k \pm 1`` multiplies it by the ratio
``\binom{\mu_k}{s_k\pm1}/\binom{\mu_k}{s_k}``. These ratios are precomputed modulo
``p`` (they are invertible since ``\mu_k < p``). A term then costs three modular
multiplications besides the row product, whatever the number of repeated classes, and
a multiset step costs the same as a dense Gray step (2.3–2.7 ns against 2.7 ns with 24
primes on the M1). Compared with the earlier GMP fallback this is 27–44× faster: 15
classes ×2 at ``n = 30`` with 40-bit entries takes 1.5 s on 8 threads instead of 61 s.

In floating point the Ryser form cancels catastrophically when classes are large: for
``J_{25}`` its terms reach ``10^{37}`` against ``\operatorname{per}(J_{25}) \approx
1.6\cdot 10^{25}``. Floating point therefore uses the Glynn form. With ``p_k`` sign
flips in class ``k``, the signed row sums are ``\sum_k(\mu_k - 2p_k)c_{k,i}``, and

```math
\operatorname{per}(A) = \frac{1}{2^{n}} \sum_{0\le p_k\le\mu_k} (-1)^{\sum p_k}
\prod_k \binom{\mu_k}{p_k} \prod_{i=1}^n \sum_k (\mu_k - 2p_k)\, c_{k,i}.
```

If some column is unrepeated, its sign is fixed instead (halving the sum, factor
``2^{-(n-1)}``), as in Glynn's formula. The rectangular weight and ``1/(n-m)!`` carry
over from rectangular Glynn. The relative error for ``J_{25}`` is then 4e-13.

### Repeated columns, cancellation-free: `:multiset_dp`

The Glynn form is still an alternating sum. For nonnegative matrices whose permanent is
much smaller than the products of their row sums, it loses about
``\log_{10}(\sum|\text{terms}| / \operatorname{per}(A))`` digits. With many repeated columns this
can exceed all sixteen (see [Floating point](@ref)). `:multiset_dp` avoids subtraction
altogether. An injective map from rows to columns is fixed by the class ``\kappa(i)`` of
each row's column, together with a choice of distinct columns within each class. If
``t_k`` rows go to class ``k``, there are ``\mu_k!/(\mu_k-t_k)!`` such choices. Processing
the rows in order and counting the used columns per class gives

```math
f_0(0) = 1, \qquad
f_r(t) = \sum_{k:\,t_k\ge 1} (\mu_k - t_k + 1)\, c_{k,r}\, f_{r-1}(t - e_k),
\qquad
\operatorname{per}(A) = \sum_{\sum_k t_k = m} f_m(t),
```

over ``0 \le t_k \le \min(\mu_k, m)``. For a square matrix the only final state is
``t = \mu``. The factor ``\mu_k - t_k + 1`` counts the columns of class ``k`` still free
for row ``r``. For a nonnegative matrix every quantity is a sum of nonnegative products,
so in floating point each ``f`` carries a relative error of order ``(m+K)\,\varepsilon``,
however small the permanent is relative to the individual terms.

The states are stored in one array, in mixed radix, and filled in a single pass in index
order. ``t - e_k`` always precedes ``t``, and the layer ``\sum_k t_k`` selects the row.
There are ``\prod_k(\min(\mu_k,m)+1)`` states, each costing about ``K`` multiply-adds:
fewer operations than the multiset series, which multiplies ``m`` row sums per term.
The memory, however, is one value per state, and the pass runs on one thread. Repeated rows of a
square matrix again go through ``A^{\mathsf T}``.

The method uses only ring operations, so it is exact for integer, rational and
Gaussian-integer inputs too. `:auto` chooses it only where its accuracy matters: real
floating-point matrices with nonnegative entries, repeated columns or rows, and at most
`MULTISET_DP_AUTO_STATES` states. Counting assignments per class is the idea behind
polynomial-time permanents of matrices with few distinct columns, and more generally of
bounded rank [Barvinok1996](@cite). For order statistics from two or more populations,
[Glueck2008](@citet) sum the same nonnegative terms explicitly.

### Sparse and banded matrices: `:frontier`

Expand the permanent one row at a time, in some row order. After ``t`` rows the partial
sums are indexed by the set ``U`` of columns used so far:

```math
F_t(U) = \sum_{\sigma:[t]\to U \text{ bijective}} \prod_{r\le t} a_{r,\sigma(r)}, \qquad
F_{t}(U \cup \{j\}) \mathrel{+}= F_{t-1}(U)\, a_{t,j} \quad (j\notin U,\ a_{t,j}\ne 0).
```

Over all subsets this is the classical ``O(n\,2^n)`` dynamic programme. A column is
*open* after the first processed row that uses it and until the last row that does.
Once it is closed, only whether it was used matters: for square ``A`` it must have
been used, so states where it was not are discarded, and for ``m < n`` the two cases
are merged. The state is therefore the set of used **open** columns, a bit mask over
at most 64 slots, and with ``f`` open columns of which ``u`` are used there are at most
``\binom{f}{u}`` states. For bandwidth ``w`` (``a_{ij} = 0`` for ``|i-j| > w``) at most
``2w+1`` columns are open, so the cost is ``O(n\,\binom{2w+1}{w}\,w)``, linear in
``n``. This is the regime of the linear-time algorithm of [LundowMarkstrom2022](@citet) for
matrices of limited bandwidth. A block-diagonal or otherwise sparse pattern with a small frontier
benefits in the same way.

The frontier depends on the row order. The planner simulates it for four orders: the
given order, rows sorted by (first, last) nonzero column, and the Cuthill–McKee order of
the bipartite graph of nonzeros and its reverse [CuthillMcKee1969](@cite), from a
pseudo-peripheral start vertex [GeorgeLiu1979](@cite). The last two do not depend on
the row or column order, so a band hidden by permutations is recovered. The planner works on
the lists of nonzeros of each row and column, built in one pass over the matrix, so it
costs O(nnz) per candidate order, and ``A^{\mathsf T}`` is the same lists swapped. For square
matrices the same four orders are tried on ``A^{\mathsf T}``. It picks the order with the fewest estimated state transitions. If
more than 64 columns are open in every candidate, `:frontier` is unavailable. The
states live in a hash table (one per row), so a transition costs about 100 dense Gray
units; `:auto` charges it accordingly. Matrices with more than half their entries
nonzero are not planned, since the frontier is then too wide to compete.

Layers of at least 4096 states are expanded in parallel, with results independent of
the thread count, including for floats. The states are cut into chunks of consecutive
states. Each chunk expands its states on some thread and sorts its contributions,
stably, into 64 groups by a hash of the successor state. Then each group's hash table
absorbs its contributions, chunk by chunk, also in parallel. Every successor state is
in one group and receives its terms in the order of a serial pass over the states. The
next layer lists the group tables in group order. Only the serial/parallel switch and
the number of groups affect the order of additions. Both are fixed constants, while
the chunk size adapts to the layer and the thread count. On the M1 (8 threads) a
bandwidth-10, 60 × 60 Float64 matrix (about 10^8 transitions) takes 0.23 s, against
1.16 s for the earlier single-table version (0.79 s on one thread). With `BigInt`
entries the gain is 2.6×, limited by allocation.

### Tree decompositions: `:treewidth`

`:frontier` expands rows in one order, a *path* through the matrix. Some patterns have
no good path but a good *tree*: an arrowhead (a band with a dense first row and column)
keeps about ``n`` columns open in every row order, yet its bipartite graph of nonzeros
(rows and columns as vertices, a nonzero as an edge) has treewidth about ``2w + 3``.
[CifuentesParrilo2016](@citet) compute the permanent in ``O(n\,2^{\omega})`` ring
operations for a tree decomposition of width ``\omega`` of that graph, and the
treewidth does not change under row and column permutations.

The planner eliminates the vertices of the bipartite graph greedily, by minimum degree
and by minimum fill, and keeps the cheaper elimination by estimated work. Eliminating
``v`` gives the bag ``\{v\} \cup N(v)`` (its remaining neighbours, which then become a
clique); the parent of that bag is the bag of the first of those neighbours to be
eliminated. Each nonzero is assigned to the bag of whichever endpoint goes first.

The DP is the matching DP on a tree decomposition [vanRooij2009](@cite), in the
bipartite setting of Cifuentes & Parrilo's §4. The table of a node maps a set ``S`` of
bag vertices to the weighted number of matchings, of the nonzeros introduced below,
that cover exactly ``S`` among the bag and every vertex already forgotten. Children's
tables are joined over the parent's bag (disjoint union of ``S``). Every nonzero assigned
to a node contains the node's vertex ``v``, so at most one of them is used, and one pass
over the table introduces them and forgets ``v``: a matched ``v`` passes on, a free ``v``
is matched along one of its nonzeros whose other endpoint is free, or stays unmatched if
allowed. A row must be matched, and so must a column when ``A`` is square (for ``m < n``
the two cases are merged). In the square case every matching edge covers one
row and one column, so ``|S \cap \text{rows}| - |S \cap \text{cols}|`` is fixed at each
node and only a binomial slice of the ``2^{|\text{bag}|}`` subsets can occur. The DP adds
only products of entries, without the signs of Cifuentes & Parrilo's inclusion–exclusion
recursion (their Lemma 10), so it is exact over any commutative ring and loses no
accuracy to cancellation in floating point. Bags hold at most 64 vertices; if the
heuristics find no decomposition within that, `:treewidth` throws an `ArgumentError`.

Two tables can only conflict on the bits that both use. A join therefore sorts the
smaller table by those bits and, for each entry of the larger one, visits only the
groups that fit in its free bits (or scans the smaller table when that is cheaper), so
it costs about the number of compatible pairs. The cost estimate follows the same
supports: a table only uses the bag vertices that a matching below can cover, and the
balance of rows and columns bounds its states on that support.

Passes over tables of at least `TREE_PARALLEL_STATES` (``2^{10}``) entries run on all
threads, with the bucketed scheme of `:frontier`: chunks of entries are expanded in
parallel, their contributions are sorted stably into 64 hash groups, and each group
absorbs them chunk by chunk, so every entry receives its terms in serial order. The
choice depends only on the table size, so the result is the same for every thread count,
bitwise for floats. On 16 threads a 90 × 90 random sparse matrix with three nonzeros per
row (width 23) takes 0.32 s, against 2.7 s on one thread; bands and arrowheads, whose
tables stay small, gain little.

Measured on a Windows development machine (2026-12-11, `BigInt`), a 200 × 200 arrowhead
of half-width 3 takes 19 ms and a shuffled 1000 × 1000 one 0.47 s; `:frontier` cannot run
either. On plain bands `:treewidth` is within about 1.2× of `:frontier` in `BigInt`; in
`Float64`, where planning is a larger share, it takes 1.5–3× as long, and `:auto`
keeps `:frontier` there.

The greedy elimination keeps its candidates in a binary heap ordered by (key, vertex),
so each step costs a few heap operations instead of a scan of all vertices. When a
vertex ``v`` is eliminated, the fill count of a vertex ``w`` outside ``N[v]`` drops by
one for each new edge between two of ``w``'s neighbours; only ``v``'s neighbours are
counted again. Planning a 1000 × 1000 shuffled arrowhead takes about 13 ms.

## GPUs: the multi-modular kernel on an accelerator

The multi-modular kernel is a natural fit for GPUs: 32-bit integer arithmetic, no
`Float64` (which Apple GPUs lack), and a result that is exact whatever the order of
evaluation. The package extension `MatrixPermanentsKernelAbstractionsExt` implements
it with KernelAbstractions.jl, so the same source runs on Metal, CUDA, ROCm, oneAPI and
on the CPU (which the test suite uses).

The ``2^b`` Gray-code indices are cut into blocks of ``2^\ell`` consecutive indices
(``\ell \le 12``). A work-item takes one block and one lane (a prime, or one embedding
of a Gaussian prime). It initialises its m row sums from the Gray code at the block
start, as the CPU blocks do, and performs ``2^\ell`` update-and-product steps in
Montgomery arithmetic, with the row sums in private memory. Neighbouring work-items
take neighbouring lanes of the same block, so their reads of ``D_{k,i,j}`` are
contiguous. Blocks are launched in waves of at most ``2^{16}`` work-items, which keeps
every dispatch short. After each wave the lane sums are copied to the host and added
modulo ``p``. Normalisation and the Chinese remainder theorem run on the CPU,
unchanged. The number of primes is the minimum the bound requires. It is not padded
to a multiple of 4, since that padding only helps the CPU's SIMD loops.

The structure-aware methods carry over where the GPU helps. Under `:auto` the matrix
is first split into blocks as on the CPU (fine Dulmage–Mendelsohn blocks, or connected
components for a rectangular matrix), and blocks with at most 16 columns are
computed on the CPU, since one device launch would cost more. The `:multiset` series
runs in the same lanes in its Ryser form, which is division-free. A work-item decodes
the counts of the largest column classes from its block number and walks the
remaining classes in the mixed-radix Gray code (Algorithm H, with its focus pointers
in private memory). It carries the binomial product in a register, updated by the same
modular ratio tables as the CPU kernel. `:auto` picks dense Glynn or the multiset series per block by
the cost model. The `:frontier` dynamic programme stays on the CPU. Its state sets are
data-dependent and usually small, a poor match for a GPU (see
`dev/notes/gpu-structured.md`).

Floating-point matrices run on backends with `Float64` (CUDA, ROCm, the CPU backend;
not Metal). The kernel is the same Gray-code walk in `Float64`/`ComplexF64`, with plain
`+`, `-`, `*` in place of Montgomery operations: dense Glynn (or Ryser, Nijenhuis–Wilf
when square), the same normalisation as on the CPU, and the rectangular popcount weight
table. One work-item sums one block of ``2^\ell`` indices; the blocks number at most
``2^{16}`` before ``\ell`` grows, up to ``\ell = 12``. The block sums are copied back
and added on the CPU in block order. The layout depends only on ``n``, so the result is
reproducible for a given size; it differs from the CPU result, whose blocks differ, by
rounding only. On an RTX 3080 Laptop GPU, whose `Float64` rate is 1/64 of its `Float32`
rate, it runs at about the speed of 16 CPU threads (0.6–1.2×, n = 26–30); data-centre
GPUs run `Float64` at half rate.

On the 8-core Apple M1 GPU the kernel is limited by integer-multiply throughput (a
Montgomery product needs several 32-bit multiplies). It is about 1.9× faster than the
8-core CPU on wide integers. For 0/1 matrices, whose permanents fit the CPU's
split-word `Int128` kernel, it is slower. See [Benchmarks](@ref).

## Floating point

Square matrices use Glynn (the default) or Nijenhuis–Wilf, both with ``2^{n-1}`` terms.
The normalisation by ``2^{n-1}`` is an exact `ldexp`. `Float16` and `Float32` inputs are
accumulated in `Float64`. For real IEEE types, the fused update/product loop is
vectorised with `@simd`. Complex and integer element types run four independent partial
products, to keep the multiplier pipeline full.

**Accuracy.** Ryser's and Glynn's formulas are alternating sums. Their rounding error is
about ``\varepsilon`` times the sum of the absolute values of the terms, not ``\varepsilon``
times the permanent. For random signed matrices the two are comparable and the
results are accurate (Glynn within 5e-14 relative for random integer matrices up to
``n = 26``, checked against the exact permanent). For nonnegative
matrices whose permanent is far below the products of their row sums, the cancellation
can be severe. For example, the matrices of the Bapat–Beg formula for order statistics
[BapatBeg1989](@cite) have two classes of ``n/2`` repeated columns. The relative error of the
Glynn multiset series against a 256-bit reference is:

| ``n`` | 20 | 40 | 60 | 80 | 100 | 200 |
|:--|:--|:--|:--|:--|:--|:--|
| Glynn multiset series | 1e-13 | 1e-10 | 8e-6 | 2e-2 | 5e1 | 4e20 |
| `:multiset_dp` | 7e-15 | 2e-15 | 1e-14 | 9e-15 | 1e-14 | 2e-13 |

`:auto` therefore uses the cancellation-free `:multiset_dp` for floating-point matrices
with repeated columns or rows, real or complex, when its states fit. Its rounding error
is relative to ``\operatorname{per}(|A|)``, which equals ``|\operatorname{per}(A)|`` for
nonnegative matrices; for signed and complex ones it was still 100 to 10000 times
smaller than that of the multiset series in every case measured (random matrices with
3 to 6 column classes, ``n`` up to 30), and the series fails outright on the complex
all-ones matrix (220 % off at ``n = 100``, `NaN` at ``n = 160``). Matrices without
repetitions stay on dense Glynn.

**Columns of different scales.** The largest terms of Ryser's and Glynn's sums are
dominated by the largest columns, so a matrix whose columns differ in scale loses digits
to cancellation even when it is random. For square matrices,
``\operatorname{per}(D_1 A D_2) = \operatorname{per}(A) \prod D_1 \prod D_2`` for
diagonal ``D_1, D_2``, and scaling by powers of two is exact in binary floating point.
Before Ryser, Glynn or the multiset series, a square floating-point matrix is therefore
balanced by powers of two: Sinkhorn's iteration scales the rows, then the columns, so
that each sum of |entries| lies in ``[1, 2)``, and repeats until nothing moves (at most
64 sweeps; dense matrices stop within about 7). The exponents are added back at the end.
Balancing removes any diagonal scaling, since ``D_1 A D_2`` and ``A`` balance to the same
matrix up to the rounding to powers of two. Scaling the largest entries alone is not
enough: when one column is much larger than the rest it holds every row's largest entry,
and a random 8×8 matrix with columns ``2^{\pm 40}`` apart lost up to 6 digits that way.
Balancing is skipped when, after each row's largest |entry| is scaled into ``[1, 2)``,
the columns' largest entries span at most 2 bits, where it gains nothing. Median
relative errors of random 18×18 `Float64` permanents with column scales spread over
``u`` bits:

| ``u`` | 0 | 4 | 8 | 16 | 32 |
|:--|:--|:--|:--|:--|:--|
| without scaling | 4e-13 | 3e-11 | 1e-5 | 6e8 | 2e40 |
| with scaling | 4e-13 | 9e-13 | 3e-13 | 1e-12 | 1e-11 |

Sparse matrices with signed or complex entries can still lose digits. Balancing stops once every sum lies within a
factor of 2 of 1, and a nearly decomposable matrix can meet that while far from doubly
stochastic, so entries that should be of order 1 stay near ``10^{-17}``. Of 300 random
8×8 matrices with 30 % nonzeros plus the diagonal and columns ``2^{\pm 40}`` apart, 10
were computed with a relative error above ``10^{-8}`` (163 before balancing); at
``n = 14``, none of 40. For such matrices, compare against `BigFloat`.

Real non-negative matrices are balanced more closely when they need it. A matrix such as
``I + λA`` with a large ``λ`` can have rows and columns of equal size and still be close to
one whose permanent is zero; its permanent is then far below the terms that the formulas
subtract. Once the columns of a non-negative matrix sum to 1, a zero permanent forces
``\sum_i (r_i - 1)^2 \ge 1/n`` for the row sums ``r_i``
[LinialSamorodnitskyWigderson2000](@cite). So if the entries differ widely in size and two
sweeps don't bring that sum below ``1/2n``, Sinkhorn's iteration is run in full, as in
`sinkhorn` below, and the matrix is scaled by the powers of two nearest to its factors.
Over 8000 random non-negative matrices of up to 8 rows, dense and sparse, with entries
spread over up to 16 orders of magnitude (zero permanents left out), the largest relative error fell from ``8 \cdot
10^{-7}`` to ``4 \cdot 10^{-15}``.

Rectangular matrices (``m < n``) can only have their rows scaled, which does not change
the rounding: a column factor would weight the assignments that use that column. For
large rectangular matrices with columns of very different scales, compare against
`BigFloat` (e.g. `permanent(big.(A))` under a larger `setprecision`), or use exact
rationals.

## Logarithmic scale: `logpermanent`

`logpermanent(A)` returns ``\log|\operatorname{per}(A)|`` and the sign (or, for
complex matrices, the phase), for permanents beyond the range of the element type:
``\operatorname{per}(J_n) = n!`` overflows `Float64` from ``n = 171``.

For exact element types the permanent is computed exactly (in `BigInt` arithmetic
where needed) and its logarithm taken once. For floating point the matrix is first
split into blocks as by `permanent`, and the logarithms of the blocks are added. Each
block is computed as ``S \cdot 2^e``: after the equilibration described under
Floating point above, every row is scaled by a power of two so that its sum of
absolute values lies in ``[2^{h-1}, 2^h)`` with ``h \approx 600/m``. Every term of
Ryser's and Glynn's formulas, and every partial sum of the methods that add products
(a sum over some rows of products of entries), is then at most about ``2^{600}`` times
the number of terms, so nothing overflows, whatever the permanent. Scaling a row by a
power of two scales every term exactly, so the digits are those `permanent` computes;
only the exponent moves into ``e``. A permanent far below this row-sum bound, more than
about 1670 bits, would underflow; that block is recomputed in `BigFloat`, whose exponent
range is practically unbounded (a 3000 × 3000 tridiagonal matrix of ones, whose
permanent is a Fibonacci number about ``2^{2082}`` against a bound of ``3^{3000}``,
takes this path).

## All minors: `permanent_minors`

`permanent_minors(A)` returns the matrix ``D`` of permanental minors,
``D_{ij} = \operatorname{per}(A \setminus \{\text{row } i, \text{column } j\})``. The
permanent is linear in each entry, so ``D_{ij} = \partial \operatorname{per}(A) /
\partial a_{ij}``, and differentiating Ryser's formula gives

```math
D_{ij} = (-1)^n \sum_{S \ni j} (-1)^{|S|} \prod_{k \ne i} \sum_{l \in S} a_{kl},
```

and Glynn's likewise, with the factor ``\delta_j`` in each term. For each subset the
``n`` products ``\prod_{k\ne i}`` come from prefix and suffix products, without
division (so zero row sums and every ring are fine), and each is added to the columns
``j`` concerned: ``O(n^2 2^n)`` in all, about ``n`` times the cost of one permanent.
Floating point uses Glynn's form on the power-of-two equilibrated matrix (for a minor,
the scale factor is that of the permanent less row ``i``'s and column ``j``'s); exact
types use Ryser's, in wrapping `Int64` or `Int128` when a bound on every minor (the
product of all but the smallest row sum of ``|A|``, and the same for columns) allows,
otherwise modulo word primes followed by Chinese remaindering. The subsets are summed
in blocks of fixed boundaries, so the result does not depend on the number of threads.

A matrix with zero entries is split into its fine Dulmage–Mendelsohn blocks, ordered so
that the matrix is block upper triangular, ``A = \begin{pmatrix} B & X \\ 0 & C
\end{pmatrix}``. A minor that removes row ``i`` and column ``j`` of ``B`` is
``D^B_{ij} \operatorname{per}(C)``, one inside ``C`` is
``\operatorname{per}(B)\, D^C_{ij}``, one with ``i`` in ``B`` and ``j`` in ``C`` is zero
(the rows of ``C`` have only the columns of ``C`` but one left), and one with ``i`` in
``C`` and ``j`` in ``B`` is ``(D^C X^{\mathsf T} D^B)_{ij}``: the column ``l`` of ``C``
left over by ``C``'s rows is matched to a row ``k`` of ``B`` through ``x_{kl}``.
Prepending one block at a time, the exponential work is done on the blocks only, and
assembling them costs ``O(n^3)``. If a maximum matching misses one row, a minor can be
nonzero only when some maximum matching misses both its row and its column (these
are the rows and columns reached by alternating paths from the unmatched ones); those
are computed by `permanent` one by one. If it misses two or more rows, every minor is
zero.

## Non-negative matrices: scaling, bounds and the Bethe permanent

For a non-negative matrix, polynomial-time methods give the permanent within a factor
exponential in ``n``, with a guarantee. All of them first remove the entries that lie on
no perfect matching (with the fine Dulmage–Mendelsohn decomposition above): they
contribute nothing to the permanent, and what remains has total support, so that it
can be scaled to a doubly stochastic matrix [SinkhornKnopp1967](@cite).

**Sinkhorn scaling.** `MatrixPermanents.sinkhorn(A)` alternates row and column
normalisation, in the log domain, until ``S = D_r A D_c`` is doubly stochastic to the
tolerance. Since the permanent is multilinear in rows and columns,
``\log\operatorname{per}(A) = \log\operatorname{per}(S) - \sum\log r_i - \sum \log c_j``
for any scaling [LinialSamorodnitskyWigderson2000](@cite).

**The Bethe permanent.** For a doubly stochastic ``\beta`` supported on ``A``, let

```math
F(\beta) = \sum_{ij} \beta_{ij}\log\frac{a_{ij}}{\beta_{ij}} + (1-\beta_{ij})\log(1-\beta_{ij}).
```

[Gurvits2011](@citet) showed, from Schrijver's permanental inequality
[Schrijver1998](@cite), that ``\log\operatorname{per}(A) \ge F(\beta)`` for **every**
such ``\beta``; the Bethe permanent is ``\log\operatorname{Bethe}(A) = \max_\beta
F(\beta)``, a concave maximisation [Vontobel2013](@cite). Conversely
``\operatorname{per}(A) \le 2^{n/2}\operatorname{Bethe}(A)`` [AnariRezaei2025](@cite),
and if the support graph has girth at least ``g``, ``\operatorname{per}(A) \le
2^{2n/g}\operatorname{Bethe}(A)`` [DongJain2026](@cite); a disjoint union of
``g``-cycles attains both. `bethe_permanent` balances each fully indecomposable block by
Sinkhorn scaling and runs belief propagation on its nonzeros,

```math
a_{ij} = \Bigl(\sum_{k\ne j} B_{ik} b_{ik}\Bigr)^{-1}, \quad
b_{ij} = \Bigl(\sum_{l\ne i} B_{lj} a_{lj}\Bigr)^{-1}, \quad
\beta_{ij} = \frac{B_{ij} a_{ij} b_{ij}}{1 + B_{ij} a_{ij} b_{ij}},
```

in the log domain with damped messages, ``O(\mathrm{nnz})`` per sweep. At a fixed point
``\beta`` is doubly stochastic and ``\partial F/\partial\beta_{ij} = \lambda_i + \mu_j``,
the optimality condition. The converse fails (every block ``[p, 1-p;\, 1-p, p]`` is doubly
stochastic), so the iteration stops only when, besides unit row and column sums, a sweep
no longer changes the beliefs. Sweeps can need thousands of steps when pairs of rows and columns
are nearly separate and nearly balanced. After 300 sweeps the undamped iteration
``x \mapsto G(x)`` of ``x = \log b`` is therefore accelerated by Anderson's method: the next
``x`` is ``G(x)`` corrected by the combination of up to 40 earlier steps that minimises the
change, weighted by ``\beta_{ij}(1-\beta_{ij})``, which is what a change of a message does to
its belief. That weight vanishes at every permutation, right or wrong, so an accelerated result is
only a candidate: 20 further sweeps must leave it alone, and its gap (below) must be at
most ``10^{-5}``. Otherwise the sweeps go on from where they were. The beliefs are then made doubly stochastic to rounding by a
final Sinkhorn pass, and

* ``F(\beta)`` is a certified lower bound on ``\log\operatorname{per}(A)``;
* for an upper bound, ``\log\operatorname{Bethe}(A) - F(\beta)`` is bounded by the
  concavity of ``F``: for any potentials with ``\lambda_i + \mu_j \ge \partial
  F/\partial\beta_{ij}`` on the support, the gap is at most ``\sum_{ij} \beta_{ij}
  (\lambda_i + \mu_j - \partial F/\partial\beta_{ij})``. With ``\mu`` from the messages
  and ``\lambda_i = \max_j(\partial F/\partial\beta_{ij} - \mu_j)``, this is zero at an
  exact fixed point and valid when the iteration has not converged. The girth factor
  is applied block by block, with each block's own girth (found by breadth-first
  search).

A 2 × 2 block (or any block whose support is one cycle) has zero Bethe entropy for every
``\beta``, so ``F`` is linear there and its maximum lies on the boundary; belief
propagation then drifts towards it, and the certificate stays valid but less tight.

**`permanent_bounds`** returns the best of these and of classical bounds: upper, the
product of row sums (or column sums) after Sinkhorn column (row) scaling, and
Bregman's bound ``\operatorname{per}(A) \le \prod_i (r_i!)^{1/r_i}`` for 0/1 matrices
with row sums ``r_i`` [Schrijver1978](@cite), applied to the pattern with every row
scaled by its largest entry; lower, the product along a perfect matching, van der
Waerden's ``\operatorname{per}(S) \ge n!/n^n`` for each doubly stochastic block, and
``F(S)``. All bounds are certified up to floating-point rounding (the doubly stochastic
matrices used are so only to rounding, and to the tolerance for ``S``).

**2 × 2 corrections.** The Bethe lower bound loses a factor up to 2 on each nearly
isolated 2 × 2 block. A disjoint union of 2 × 2 all-ones blocks attains the
``2^{n/2}`` of Anari and Rezaei. `permanent_bounds` recovers this loss with the
correction of [NarangPerkins2026](@citet), their Algorithm 2.

Take a vertex-disjoint family of blocks ``Q = (\{\ell_1, \ell_2\}, \{r_1, r_2\})``
with four positive entries. Let the orientation weights be
``U = a_{\ell_1 r_1} a_{\ell_2 r_2}`` and ``V = a_{\ell_1 r_2} a_{\ell_2 r_1}``, and
let ``s_Q = 1 + \min(U, V)/\max(U, V)``. For each block, delete one edge of the
lighter orientation (the one of smaller belief), and divide the entries from
``\ell_1, \ell_2`` to the other columns by ``s_Q``. Call the result ``H``. Then
``\prod_Q s_Q \operatorname{per}(H) \le \operatorname{per}(A)`` (their eq. (3.2)).
Each perfect matching of ``H`` spans a flip orbit in ``A``: on every block it closes,
both orientations are allowed, and the division charges a factor ``s_Q`` to every
block it leaves open. With Gurvits' bound for ``H``,
``\log\operatorname{per}(A) \ge \sum_Q \log s_Q + F_H(\beta_H)``.

The argument holds for any family. The paper chooses one with constants it does not
compute, so the theorem's ``(\sqrt2 - \varepsilon)^n`` guarantee is not used; only
the bound is. The candidates are pairs of rows whose two largest beliefs lie on the
same two columns. For each leakage threshold ``\lambda`` in 0.05, 0.1, 0.25, 0.5 and
``\infty`` (the belief mass leaving the block, their Definition 1.5), blocks are
chosen greedily by ``\log s_Q``. One Bethe computation on ``H`` follows for each
distinct family, and the best bound is kept. The bound is exact for disjoint
weighted 4-cycles. [Anari2026](@citet) proves a similar result with a different,
paired certificate, which is not implemented.

## Estimates: `permanent_estimate`

`permanent_estimate` returns a [`PermanentEstimate`](@ref MatrixPermanents.PermanentEstimate):
the value on a log scale with its phase, a sampling standard error, and certified
bounds, kept in separate fields. Four methods produce one.

**Gurvits' estimator** (`:gurvits`, the default) samples Glynn's formula: for ``x``
uniform on ``\{\pm1\}^n``, ``X = \prod_i x_i \prod_j (Ax)_j`` has mean
``\operatorname{per}(A)`` and ``|X| \le \|A\|_2^n``. Its error is additive, of order
``\|A\|_2^n/\sqrt N``, so it gives a relative error only when the permanent is not much
smaller than ``\|A\|_2^n``.

**Mann's walk estimator** (`:walk`) gives a relative error for permutationally dominant
matrices [Mann2026](@cite) (a preprint). Let ``\pi(u)`` be the column of the largest
entry of row ``u``. ``A`` is ``\mu``-permutationally dominant if ``\pi`` is a
permutation and ``\mu\sum_{v\ne\pi(u)}|a_{uv}| \le |a_{u\pi(u)}|`` for every row. The
package takes the larger ``\mu`` of ``A`` and ``A^{\mathsf T}``; for ``I + \lambda A``
with ``A`` non-negative with zero diagonal, that is ``1/(\lambda\, r(A))``, with
``r(A)`` the smaller of the largest row sum and the largest column sum. Writing the
permanent as a sum over permutations ``\sigma`` relative to ``\pi`` and grouping each
``\sigma`` by its cycles of length at least 2 gives a polymer model
(Mann, Lemma 1):

```math
\operatorname{per}(A) = \Bigl(\prod_u a_{u\pi(u)}\Bigr) Z, \qquad
Z = \sum_{\Gamma} \prod_{\gamma\in\Gamma} w_\gamma, \qquad
w_\gamma = \prod_{u\in\gamma} \frac{a_{u\pi(\gamma(u))}}{a_{u\pi(u)}},
```

summed over sets ``\Gamma`` of vertex-disjoint cycles. For ``\mu > 1``, ``\log Z`` is an
absolutely convergent sum over closed walks: loop erasure maps the closed walks from
``u`` one to one onto the pyramids of Viennot's heaps of pieces whose last cycle
contains ``u`` (Lemmas 2–3). One sample is a random walk: start at a uniform row ``u``.
From ``v``, step to ``x \ne v`` with probability ``|a_{v\pi(x)}|/|a_{v\pi(v)}|``, or
stop with the remaining probability, at least ``1 - 1/\mu``. Erase loops as they close.
Each return to ``u`` closes a cycle ``\gamma``; with ``\Gamma`` the cycles erased so
far, add

```math
(-1)^{|\Gamma|-1}\,\frac{n}{|\Gamma|\,|\gamma|}\prod_{\gamma'\in\Gamma}\frac{w_{\gamma'}}{|w_{\gamma'}|}
```

to ``X``. Then ``\mathbb E[X] = \log Z`` and ``\mathbb E|X|^2 \le
n^2(\mu^2+1)/(4(\mu^2-1)^2)``, and a walk takes ``\mu/(\mu-1)`` steps on average
(Lemma 4). Each step costs ``O(1)`` with one alias table per row (``O(n^2)`` to build).
The product of the phases of the erased cycles is the product of the phases of the
steps taken, so it is kept as a running product. The estimate is
``\sum_u\log a_{u\pi(u)} + \bar X``, and the standard error of ``\bar X`` is the
standard error of the log-permanent.

With `rtol` ``=\varepsilon``, the number of samples comes from Chebyshev's inequality
with the bound of Lemma 4. ``N = \lceil 4\,\mathbb E|X|^2/(\delta\varepsilon^2)\rceil``
makes ``|\bar X - \log Z| < \varepsilon/2`` with probability at least ``1-\delta``.
That gives ``|\operatorname{per} - \hat Z| \le (e^{\varepsilon/2}-1)|\operatorname{per}| \le
\varepsilon|\operatorname{per}|``, since ``|1-e^z| \le e^{|z|}-1``. At ``\delta = 1/6``
this is Mann's Theorem 5, ``N = \lceil 6n^2\varepsilon^{-2}(\mu^2+1)/(\mu^2-1)^2\rceil``.
The reported `bound` is the same inequality at the ``N`` used and the confidence
`conf`. Both the cost of a sample, ``\propto 1/(\mu-1)``, and the guaranteed ``N``,
``\propto 1/(\mu-1)^2``, grow as ``\mu \to 1``. Hence the floor ``\mu \ge 1.25``
(`mumin`): at ``n = 25`` and ``\varepsilon = 0.01``, ``\delta = 1/6``, the guarantee
needs about 15 s at ``\mu = 1.25`` and 200 s at ``\mu = 1.1`` on one core of an AMD
Ryzen 9 5900HX. The bound of Lemma 4 is a worst case. The measured second moments were
16 times smaller (``\mu = 4``) to 530 times smaller (``\mu = 1.1``), so the standard
error is usually far below the guaranteed half-width.

**Sequential importance sampling** (`:sis`) is for non-negative matrices: Rasmussen's
unbiased estimator [Rasmussen1994](@cite), with the refinements of
[ElbekEtAl2026](@citet) (a preprint; their variant `local_threshold`). Each fine
Dulmage–Mendelsohn block is scaled to a doubly stochastic ``S`` first, with
``\operatorname{per}(B) = \operatorname{per}(S)\, e^{-\sum\log r_i - \sum\log c_j}``. A
trajectory matches the block one pair at a time:

* it takes the active vertex, row or column, of least remaining degree (buckets kept
  incrementally, ``O(n + \mathrm{nnz})`` per trajectory);
* it draws a partner with probability proportional to its entry times the partner's
  current scaling factor, and multiplies the weight by entry / probability;
* after the step, the rows and columns within two steps of the removed pair are
  renormalised against the scaling before the step (the paper's Local repair);
* when the chosen pair's scaled entry is below 0.33, the residual is filtered by the
  Dulmage–Mendelsohn decomposition. Entries on no perfect matching are dropped, or the
  trajectory ends with weight 0 if there is none.

The weight's expectation is the permanent: expanding along the chosen vertex shows it
step by step, since the vertex choice depends only on the history, every entry with a
positive child permanent has a positive probability, and filtering removes only entries
whose child permanent is zero. The estimate is the mean weight, with its relative
standard error as `logstderr` and the effective sample size ``(\sum w)^2/\sum w^2`` as
`ess`. With `marginals = true`, the weighted frequency with which each entry is used
estimates its marginal ``a_{ij}\operatorname{per}(A_{ij})/\operatorname{per}(A)``. The
certified bracket of `permanent_bounds` is reported alongside, and an estimate outside
it is flagged in `status`. Weights are kept as logarithms. Trajectories run in blocks
of 256 on independent streams, reduced in a fixed order, so results do not depend on
the number of threads. Estimating each block separately avoids the weight dispersion
that whole-matrix trajectories accumulate across blocks.

[`sample_permutations`](@ref) hands the same trajectories to a function of the caller's,
one permutation and log weight at a time. There a sample must be a permutation of the whole
matrix, so its weight is the product of the blocks' weights, and the dispersion that
separate estimates avoid does accumulate. Its `ess` and `logstderr` are those of the products.

**Belief-propagation proposals** (`proposal = :bp`, the choice of `:auto`) follow
[ChenLiu2026](@citet) (a preprint). Sinkhorn scaling ignores the coupling around
cycles. On a weighted 6-cycle whose two matchings weigh 2 and 10, it gives the heavier
branch probability 0.63, where the exact value is 0.83. Their proposal uses fractional
cavity belief propagation on ``S``, with messages ``a_e`` (row side) and ``b_e``
(column side):

```math
a_{ij} = \frac{f_{ij}}{\sum_{k \ne j} S_{ik} b_{ik} f_{ik}}, \quad
b_{ij} = \frac{f_{ij}}{\sum_{l \ne i} S_{lj} a_{lj} f_{lj}}, \quad
f_e = (1 + S_e a_e b_e)^{-(1-\gamma_e)/2}.
```

Its positive fixed points minimise a convex fractional Bethe free energy (their
Theorem 3.2). ``\gamma_e \in \{3/4, 1/2\}`` is chosen on edges in many 4-cycles, from the
return probability of a 4-step non-backtracking walk (their eq. (5)). On the other edges they
use ``\gamma_e = 1``, standard Bethe belief propagation, and we use ``15/16``. With
``\gamma = 1`` the messages can collapse onto a single permutation, on matrices such as
``I + A`` with a sparse ``A`` whose entries are below 1. Its beliefs are then 0 and 1, far
from the marginals. The other permutations are drawn too rarely and carry huge weights when
they are, so most estimates are too low, and neither `logstderr` nor `ess` shows it.

- **Root.** The messages are iterated with damping to a fixed point (up to 600 or 800
  sweeps).
- **Proposal.** Each trajectory starts from the root messages. A row pivot draws a
  column with probability
  ``q = (1-\varepsilon)\,\hat p + \varepsilon\, S_e/\sum S``, where
  ``\hat p \propto S_e b_e f_e`` (``S_e a_e f_e`` for a column pivot) and
  ``\varepsilon = 0.05`` (theirs is 0.005). The defensive term gives every active entry a positive
  probability whatever the messages, so the estimator stays unbiased.
- **Repair.** After the pair is removed, the messages are relaxed outward from the
  vertices that lost an edge, in FIFO order. A neighbour is queued when an edge's
  message moved by more than 5%. The repair stops after ``\max(32, 4|E|)`` edge
  updates.
- **Exact tail.** Once 12 rows remain, the residual is finished exactly: dynamic
  programming over column subsets, ``2^{12} \cdot 12`` operations, gives its
  permanent and draws a completion with the exact conditional probabilities. This is
  essential. On a small residual such as a single 4-cycle, belief propagation with
  ``\gamma = 1`` drives its beliefs to 0 and 1, and the weights acquire a heavy tail.

Both departures were chosen by the variance of the weights, measured on samples of the exact
distribution or, for more than 18 rows, of a re-weighted reference sample. On 18-row matrices
``I + A/2``, the worst ``\mathbb{E}[w^2]/Z^2`` had been 850. On 100-row 3-regular and grid
blocks, where ``\gamma = 1`` works, the change multiplies it by about 2 to 2.5.

A trajectory costs more than with Sinkhorn proposals, but the effective sample size is
far larger on sparse and weighted blocks. The figures that follow were measured with the
settings of the paper, before these two changes. On blocks of 100 to 300 rows that are
banded, cyclic, 3-regular or grid-shaped, ESS per second rose by 2× to 70×. On
3-regular and banded blocks, the Sinkhorn estimate fell several standard errors below
the value. In those cases its ESS was 1 to 14 out of 2000. Blocks of up to 12 rows are
computed exactly this way, with zero variance.

**The Bethe approximation** (`:bethe`) is `bethe_permanent` with the bracket of
`permanent_bounds` (above). The Bethe permanent is itself a lower bound. On dense
matrices van der Waerden's bound can be larger, and the value is then raised to it.

**`:auto`** splits the matrix into its fine Dulmage–Mendelsohn blocks. For each block it
uses the exact value when `plan` estimates at most `maxwork` units of work. Otherwise it
uses the walk when ``\mu \ge`` `mumin` (and `allow_random`), with the certified bracket
of `permanent_bounds` for a non-negative real block. Otherwise, for a non-negative real
block, it uses sequential importance sampling with belief-propagation proposals
(`proposal = :sinkhorn` selects the Sinkhorn proposals; the Bethe approximation when
`allow_random = false`), and otherwise it refuses, naming the block. Logarithms and
bounds add over the blocks, and standard errors combine as a root sum of squares (each block has its own random stream). A sampled estimate that falls
outside its certified bracket is reported in `status`. `MatrixPermanents.plan(A)`
reports the regime and ``\mu`` that `:auto` would use.

**Sparse input.** The non-exact methods only ever use the nonzeros: the support of
`permanent_bounds`, `bethe_permanent` and `sinkhorn` is stored by rows and columns, the
sampler's graph likewise. The package extension `MatrixPermanentsSparseArraysExt` lets a
`SparseMatrixCSC` reach them without an n × n matrix in between:

- The core reads a matrix through two internal hooks: one visits the entries that may be
  nonzero, and one builds an n × n result. For a dense matrix they visit every entry and
  return a dense matrix. For a `SparseMatrixCSC` the extension visits the stored entries
  and returns `beliefs`, `S` and `marginals` sparse.
- The entries are put in row order with columns increasing, as a dense scan would put
  them, so the support, every sum over it and the random streams are the same: the
  results equal those for `Matrix(A)`, bit for bit.
- The walk needs ``n^2`` alias tables for a dense matrix. For sparse input each row gets
  a table over its own nonzeros, and the slot of ``\pi(v)`` stands for stopping. That
  is the same distribution, drawn differently, so a sparse and a dense walk give
  different samples of the same estimator.
- `:auto` plans and computes exactly only on dense blocks (the frontier, multiset and
  treewidth planners need one). A sparse block of at most 2048 rows is made dense and
  treated as for dense input. A larger one goes to the walk, SIS or the Bethe
  approximation directly.

Memory is O(nnz). For example, the walk on a 10⁵ × 10⁵ tridiagonal matrix takes 59 MiB
and 0.03 s for 10⁴ samples, where one dense copy would take 80 GB.

## Hafnians and the permanental polynomial

**Hafnian and loop hafnian.** For a symmetric ``A`` of order ``n = 2N``, `hafnian`
and `loop_hafnian` use the power-trace formula of [BjorklundGuptQuesada2019](@citet).
Pair the vertices as ``(1,2), (3,4), \dots``. For a subset ``Z`` of the pairs, let
``A_Z`` be the rows and columns of those pairs, ``X`` the swap within each pair,
``B = XA_Z`` and ``v`` the diagonal of ``A_Z``. Then

```math
\operatorname{haf}(A) = \sum_{Z} (-1)^{N-|Z|}\,[\lambda^N]
\exp\Bigl(\sum_{k=1}^{N} \frac{\operatorname{tr}B^k}{2k}\lambda^k\Bigr),
```

and the loop hafnian adds ``v B^{k-1} X v^{\mathsf T}/2`` to the ``k``-th term.
Inclusion–exclusion over ``Z`` leaves exactly the families of closed alternating walks
(and, with loops, open walks between two loops) that use every pair once, which are
the perfect matchings. The loop term is the weight of the open walks
``x \to X(x) \to y_1 \to X(y_1) \to \dots``, a step ``X(y) \to y'`` weighing
``(XA_Z)_{y y'}``. Eq. (3.26) as printed in arXiv:1805.12498v3 has
``v(XB)^{k-1}v^{\mathsf T}`` instead, which gives ``\operatorname{lhaf}`` of
``\operatorname{diag}(2, 1)`` as 2.5 instead of 2. The two agree on the all-ones
matrices of the paper's benchmarks, so those cannot show the difference. The form
above agrees with brute-force enumeration in the tests and with the loop term of
Bulmer et al. (2021, eq. B3) and The Walrus.

The paper takes the traces from a Schur decomposition, in ``O(n^3)`` per subset. That
step is not exact, and it would need LAPACK, so here they come from powers of ``B`` up
to ``\lceil N/2\rceil`` (``\operatorname{tr}B^{a+b} = \sum_{ij}(B^a)_{ij}(B^b)_{ji}``),
``O(n^4 2^{n/2})`` in all. The coefficients ``e_m`` of the exponential satisfy
``2m\,e_m = \sum_{k=1}^m h_k e_{m-k}``, where ``h_k`` is the ``k``-th trace plus ``k``
times the loop term. For exact types ``E_m = m!\,2^m e_m`` obeys the division-free
recurrence ``E_m = \sum_k h_k E_{m-k} 2^{k-1}(m-1)!/(m-k)!``, computed in `BigInt` (or
`Rational{BigInt}`). The sum over ``Z`` is divided by ``N!\,2^N`` once, exactly.
Floating-point matrices use the recurrence directly; the alternating sum cancels as
Ryser's formula does. An odd-order loop hafnian gets an isolated vertex with a unit
loop. The subsets are summed in fixed blocks in order.

**Permanental polynomial.** `permanental_polynomial(A)` returns the coefficients of
``\operatorname{per}(xI + A) = \sum_k c_k x^{n-k}``, where ``c_k`` is the sum of the
``k\times k`` principal sub-permanents. It evaluates ``\operatorname{per}(xI + A)``
exactly at ``x = 0, \dots, n`` with `permanent` in the wide exact type. It then
interpolates with Newton's forward differences, ``\Delta^k p(0)/k!`` in the falling
factorial basis, expanded to powers of ``x``. All arithmetic is exact, and
floating-point input is refused.

## Threads and determinism

The ``2^b`` Gray-code indices are cut into ``2^{\min(9,\max(0,\,b-12))}`` contiguous
blocks. This count depends only on ``b``. Each block initialises its row sums from
``g_{\text{start}}`` in O(mb) and runs independently. Blocks are distributed over at most
`Threads.nthreads()` tasks, and their partial sums are reduced sequentially in block
order. The floating-point evaluation order is therefore fixed by the matrix size alone,
and results are bitwise reproducible across thread counts. Exact types are exact in any
case. The DPs of `:frontier` and `:treewidth` parallelise large layers and passes with
fixed hash groups (see their sections), and are likewise reproducible.

## `:auto` and its calibration

`:auto` minimises a cost model over the methods valid for the element type:

* naive: `NAIVE_SCAN_COST` × ``n\sum_{i<m} n!/(n-i)!`` column scans;
* Gray-code methods: `GRAY_SETUP_COST` + ``s\,(`` `GRAY_STEP_COST` ``+ m) + p\,m``, with
  ``s`` steps (``2^{n-1}`` for Glynn and Nijenhuis–Wilf, ``2^n`` for Ryser) and ``p``
  multiplied steps (``p = s``, except rectangular Ryser, where ``p = \sum_{c≤m}\binom{n}{c}``).

For exact integers, each cost is multiplied by the relative cost of the accumulator
that the method needs: `INT128_SPLIT_COST` or `INT128_COST` at 128 bits, then
`MOD_BASE_COST + MOD_LANE_COST·K` for the multi-modular tier with ``K`` primes (dense
series and `:multiset`), or `BIGINT_COST` beyond the prime table. When the best of these exceeds `STRUCTURE_MIN_COST`,
`:multiset` (a Gray series of ``\prod_k(\mu_k+1)`` steps plus `MULTISET_DIGIT_COST` per
repeated class in each multiplied term) and `:frontier` (`FRONTIER_SETUP_COST` per
entry plus `FRONTIER_COST` per estimated state transition, scaled by
`FRONTIER_INT128_COST`/`FRONTIER_BIGINT_COST` for wide accumulators) are also costed.
So is `:treewidth`: `TREE_SETUP_COST` per entry plus `TREE_FILL_COST`·nnz²/(m+n) for
planning, plus `TREE_COST` per unit of the planner's estimate, with the same factors for
wide accumulators. The planning charge is checked first: if it alone exceeds the best
cost so far, no tree is planned, and if `:treewidth` wins, its plan is handed to the
run. Matrices with more than half their entries nonzero are skipped, as for `:frontier`.
The tree constants were measured on a Windows x86-64 machine and scaled by the
frontier DP's measured costs there, so that both use the M1 units.
For floating point (real or complex) with repeated columns or rows, `:multiset_dp`
(`MULTISET_DP_COST` per state and class) replaces `:multiset` for accuracy whenever
it has at most `MULTISET_DP_AUTO_STATES` states.
Before any of this, `:auto` splits the matrix into blocks, if it has a zero entry
(without one, the bipartite graph is complete, connected and fully indecomposable):
the fine Dulmage–Mendelsohn blocks of a square matrix, the connected components of a
rectangular one. Square `Float64` and `ComplexF64` matrices with at most
`SMALL_GLYNN_MAX_N` rows that do not split bypass the cost model: Glynn's formula is evaluated directly, with one allocation and without
copying the input, because at these sizes the setup of the general kernel costs more
than the series. This makes many small calls, as in boson-sampling simulations, cheap.
The constants live in `src/thresholds.jl`. They were
calibrated on an Apple M1 with `benchmark/calibrate.jl`, which times every method across
sizes and element types and prints the fitted constants. To re-tune on another machine:

```
julia --project=benchmark -t auto benchmark/calibrate.jl
```

The constants affect only speed, never results.

## References

```@bibliography
Pages = ["algorithms.md"]
Canonical = false
```

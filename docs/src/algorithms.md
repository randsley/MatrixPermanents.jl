# Algorithms

Throughout, ``A`` is ``m × n`` with ``m ≤ n``. Taller matrices are transposed, since
``\operatorname{per}(A) = \operatorname{per}(A^{\mathsf T})``. Rows are indexed by ``i``
and columns by ``j``.

## One Gray-code engine

Ryser's formula, the Nijenhuis–Wilf formula and Glynn's formula, square or rectangular,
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

(Ryser 1963; Masschelein, Richer & Ayers 2025, eq. 6).

### Rectangular Glynn

Masschelein, Richer & Ayers (2025) pad ``A`` with ``n-m`` rows of ones to an ``n × n``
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
* for square ``A``, the Carlen–Lieb–Loss bound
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
``\operatorname{per}(A)`` uniquely in ``(-M/2, M/2]``. Garner's algorithm recovers it.

* **Primes.** The 4096 largest primes ``p \equiv 1 \pmod 4`` below ``2^{31}``, found
  at precompile time by a deterministic Miller–Rabin test with bases 2, 7 and 61
  (correct below ``4.7 \cdot 10^9``).
* **Arithmetic.** Montgomery form with ``R = 2^{32}``: a product is one widening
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

`method = :dft` implements Fonollosa's discrete-Fourier formula (Fonollosa 2026). The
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
Fonollosa (2026b) shows that ``2^n - 2^{\lfloor \log_2 n\rfloor}`` is the smallest valid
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

## Floating point

Square matrices use Glynn (the default) or Nijenhuis–Wilf, both with ``2^{n-1}`` terms.
The normalisation by ``2^{n-1}`` is an exact `ldexp`. `Float16` and `Float32` inputs are
accumulated in `Float64`. For real IEEE types, the fused update/product loop is
vectorised with `@simd`. Complex and integer element types run four independent partial
products, to keep the multiplier pipeline full.

## Threads and determinism

The ``2^b`` Gray-code indices are cut into ``2^{\min(9,\max(0,\,b-12))}`` contiguous
blocks. This count depends only on ``b``. Each block initialises its row sums from
``g_{\text{start}}`` in O(mb) and runs independently. Blocks are distributed over at most
`Threads.nthreads()` tasks, and their partial sums are reduced sequentially in block
order. The floating-point evaluation order is therefore fixed by the matrix size alone,
and results are bitwise reproducible across thread counts. Exact types are exact in any
case.

## `:auto` and its calibration

`:auto` minimises a cost model over the methods valid for the element type:

* naive: `NAIVE_SCAN_COST` × ``n\sum_{i<m} n!/(n-i)!`` column scans;
* Gray-code methods: `GRAY_SETUP_COST` + ``s\,(`` `GRAY_STEP_COST` ``+ m) + p\,m``, with
  ``s`` steps (``2^{n-1}`` for Glynn and Nijenhuis–Wilf, ``2^n`` for Ryser) and ``p``
  multiplied steps (``p = s``, except rectangular Ryser, where ``p = \sum_{c≤m}\binom{n}{c}``).

For exact integers, each cost is multiplied by `INT128_COST` or `BIGINT_COST` for the
accumulator that the method needs. The constants live in `src/thresholds.jl`. They were
calibrated on an Apple M1 with `benchmark/calibrate.jl`, which times every method across
sizes and element types and prints the fitted constants. To re-tune on another machine:

```
julia --project=benchmark -t auto benchmark/calibrate.jl
```

The constants affect only speed, never results.

## References

* H. J. Ryser, *Combinatorial Mathematics*, Carus Mathematical Monographs 14, MAA (1963).
* A. Nijenhuis and H. S. Wilf, *Combinatorial Algorithms*, 2nd ed., Academic Press (1978),
  ch. 23.
* K. Balasubramanian, *Combinatorics and diagonals of matrices*, PhD thesis, Indian
  Statistical Institute, Calcutta (1980).
* E. Bax and J. Franklin, *A finite-difference sieve to count paths and cycles by length*,
  Inform. Process. Lett. 60 (1996) 171–176.
* D. G. Glynn, *The permanent of a square matrix*, European J. Combin. 31 (2010)
  1887–1891.
* E. Carlen, E. H. Lieb and M. Loss, *An inequality of Hadamard type for permanents*,
  Methods Appl. Anal. 13 (2006) 1–17.
* C. Masschelein, M. Richer and P. W. Ayers, *Optimizing and benchmarking the computation
  of the permanent of general matrices*, arXiv:2510.03421 (2025).
* J. A. R. Fonollosa, *Ryser, Glynn, and the discrete Fourier transform: orthogonal
  schemes for the permanent*, arXiv:2607.09949 (2026).
* J. A. R. Fonollosa, *Minimum modulus for the unique multiset-sum problem*,
  arXiv:2607.08366 (2026) (cited above as Fonollosa 2026b).
* P. L. Montgomery, *Modular multiplication without trial division*, Math. Comp. 44
  (1985) 519–521.
* H. L. Garner, *The residue number system*, IRE Trans. Electron. Comput. EC-8 (1959)
  140–147.
* G. Jaeschke, *On strong pseudoprimes to several bases*, Math. Comp. 61 (1993) 915–926.

# The loop term of the Björklund–Gupt–Quesada formula

`loop_hafnian` (src/hafnian.jl) uses the power-trace formula of A. Björklund,
B. Gupt and N. Quesada, *A faster hafnian formula for complex matrices and its
benchmarking on a supercomputer*, ACM J. Exp. Algorithmics 24 (2019),
doi:10.1145/3325111 (verified with Scite, no notices), arXiv:1805.12498v3 (1 May
2019). The loop term of eq. (3.26), as printed in arXiv v3, gives wrong values. This
note records what is printed, what is wrong, the corrected term, and the evidence. It
is a starting point for a fuller write-up.

Status: the package uses the corrected term. The test suite checks it against
brute-force enumeration for n ≤ 10, and against the telephone numbers.

## What the paper prints

Read in the arXiv v3 text on 2026-12-14. Indices are 0-based, n = 2N.

- (3.19)–(3.20): `Ã = XA`, with `X = ⊕_{i=1}^{N} σ_x`. The paper calls `Ã` the
  "column-swapped" version of A. Multiplying by X on the left swaps rows, not columns.
  For the traces it makes no difference, because `tr((XA_Z)^k) = tr((A_Z X)^k)`.
- `Ã_(Z)`: the rows and columns `{2i, 2i+1 : i ∈ Z}` of `Ã`. Z keeps both members of
  each pair, so `Ã_(Z) = X A_Z`, where X is the pair swap of the right size.
- (3.25): `lhaf(A) = Σ_{Z ⊆ [N]} (−1)^{N−|Z|} (1/N!) dᴺ/dλᴺ q(λ, Ã_(Z), diag(A_(Z)))|_{λ=0}`.
- (3.26): `q(λ, B, v) = Σ_{j=1}^{N} (1/j!) (Σ_{k=1}^{N} (tr(Bᵏ)/(2k) + v(XB)^{k−1}vᵀ/2) λᵏ)ʲ`,
  with "diag(B) … the diagonal components of the matrix B as a row vector".

With `B = X A_Z`, the printed loop term is `v (XB)^{k−1} vᵀ = v A_Z^{k−1} vᵀ`.

## The counterexample

Take `A = diag(2, 1)`. Then n = 2, N = 1, and the only perfect matching with loops is
the two loops, so `lhaf(A) = a₀₀a₁₁ + a₀₁ = 2`.

- Z = ∅ contributes nothing.
- For Z = {0}: `B = XA = [0 1; 2 0]`, so `tr B = 0`. The k = 1 loop term is
  `v vᵀ/2 = (4 + 1)/2 = 2.5`.

The printed formula gives 2.5.

For a general symmetric 2 × 2 matrix the printed formula gives
`a₀₁ + (a₀₀² + a₁₁²)/2`, while the true value is `a₀₁ + a₀₀a₁₁`. The two differ by
`(a₀₀ − a₁₁)²/2`.

## The corrected term

The term used in the package, with `B = X A_Z`:

```
tr(Bᵏ)/(2k) + v B^{k−1} X vᵀ/2
```

Equivalent forms:

- `v X (A_Z X)^{k−1} vᵀ/2` (transpose it; A_Z and X are symmetric). This is the form
  in Bulmer et al. and The Walrus, below.
- `v (X A_Z)^{k−1} X vᵀ/2`.

Derivation, from the paper's own definitions (§3.1). An A(Z)-alternating walk of odd
length with loops at both ends has three parts:

- a loop at a vertex x;
- the pair edge `x → X(x)`, then k − 1 rounds of an edge of A followed by a pair
  edge, ending at `X(y_{k−1})`;
- a loop at the end.

A step `X(y) → y'` along an edge of A, followed by the pair edge `y' → X(y')`, weighs
`A_{X(y), y'}`. Written from y to y', that is `(X A_Z)_{y y'} = B_{y y'}`. So the open
walks with k pair edges weigh

```
Σ_{x,y} v_x B^{k−1}_{x y} v_{X(y)} = v B^{k−1} X vᵀ,
```

and each is counted once in each direction, hence the 1/2. At k = 1 this is
`v X vᵀ/2 = Σ_pairs v_{2i} v_{2i+1}`: two loops joined by their pair edge. That is
the term `a₀₀a₁₁` the counterexample needs.

## When the printed term happens to be right

In the table below, "printed" is eq. (3.26) as printed, "corrected" is the package's
term, and the last column is brute-force enumeration. All arithmetic is exact
rational. To reproduce it, run `julia --project=. dev/notes/bgq-loop-hafnian.jl`
(code written for this note).

| matrix | printed | corrected | brute force |
|---|---:|---:|---:|
| diag(2, 1) | 5/2 | 2 | 2 |
| all-ones, n = 6 (complete graph with unit loops) | 76 | 76 | 76 |
| random off-diagonal, unit diagonal, n = 6 | 71 | 129 | 129 |
| diagonal constant on each pair, n = 6 | 300 | 228 | 228 |
| random symmetric, n = 6 | 4549 | 2567 | 2567 |
| random symmetric, n = 8 | −6670 | 850 | 850 |

The two terms agree when, for every Z, X commutes with `A_Z` and fixes v. The
all-ones matrix is such a case. They also agree for k ≤ 2 whenever `Xv = v`, and
differ from k = 3 on in general (the unit-diagonal row). The paper's
accuracy benchmarks (§4) use complete graphs with loops, whose values are the
telephone numbers (2.9), and complete bipartite graphs. In the first family the
two terms agree, and in the second there are no loops. Those benchmarks therefore
cannot detect the error.

## Independent confirmation

- **The Walrus** (XanaduAI/thewalrus, `thewalrus/_hafnian.py`, function `f_loop`;
  code read, not run). Its loop term is
  `factor = powtrace[i] / (2 * i) + (XD_S @ D_S) / 2`, followed by
  `XD_S = XD_S @ AX_S`. Here `AX_S = A_Z X` and `XD_S = vX` (the diagonal with the
  pair entries swapped). So term k is `vX (A_Z X)^{k−1} vᵀ/2`, the corrected term.
  The pairing there is i ↔ i + N rather than 2i ↔ 2i + 1, which makes no difference.
- **Bulmer et al.**, *The boundary for quantum advantage in Gaussian boson
  sampling*, arXiv:2108.01622v1 (3 Aug 2021; preprint version read; publication not
  confirmed here), Appendix B, eq. (B3):
  `Tr((CX)ᵏ)/(2k) + vX(CX)^{k−1}vᵀ/2`, with C the submatrix `A_Z` (not swapped) and
  v its diagonal. This is again the corrected term. They cite Björklund, Gupt and
  Quesada for it and do not say that they changed it. Their (B2) has the sign
  `(−1)^{|Z|}` where Björklund, Gupt and Quesada have `(−1)^{N−|Z|}`. This was not
  checked; it may come from Z indexing the excluded pairs.

## To elaborate

1. **The published version.** Check eq. (3.26) in ACM JEA 24 (doi:10.1145/3325111),
   and in arXiv v1 and v2. Not done: the journal text was not accessible here. If the
   journal version is right, the error is in arXiv v3 only.
2. **A short proof.** Write out the corrected term from the generating function of
   §3.3 for the open walks, with the double counting made explicit. Include the
   closed form for 2 × 2 matrices and the case analysis above.
3. **Characterise agreement.** Find exactly which matrices the printed term gets
   right: all Z with `X A_Z X = A_Z` on the span of v, or something weaker.
4. **Report it.** Possibly contact the authors or post an erratum note. Decide after
   item 1.
5. **Numerical accuracy (a related improvement).** Bulmer et al. (B10) replace
   inclusion–exclusion by a finite-difference sieve over δ ∈ {±1}^N, as in Glynn's
   formula, and report a relative error below 1e-8 up to N = 60. The floating-point
   path here uses inclusion–exclusion. The sieve could replace it for Float64 and
   ComplexF64 input.

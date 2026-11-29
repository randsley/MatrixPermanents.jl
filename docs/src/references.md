# References

The bibliography lives in
[`docs/src/refs.bib`](https://github.com/randsley/MatrixPermanents.jl/blob/main/docs/src/refs.bib).
Each entry was checked against its DOI record. Each also carries an `annote` field
saying where the work is used in the package, or why it is relevant.

## Further reading

Work that the package does not implement, but that bears on it:

* **Sparse matrices.** SkipPer [Kaya2019](@cite) restructures a sparse matrix,
  skips steps of Ryser's sum and parallelises the rest. It is an alternative to
  `:frontier` when the frontier is wide but the matrix is still sparse.
  Algebraic decision diagrams [Chakraborty2019](@cite) memoise the same kind of
  dynamic programme symbolically, for sparse, dense and similar-row 0/1 matrices.
* **Structured matrices.** A canonical trellis with vertex merging
  [Kiah2021](@cite) gives ``O(n^{t+1})`` for ``t`` distinct rows and ``O(\varphi^n)``,
  ``\varphi < 2``, for random sparse matrices.
* **Rectangular permanents.** [Kucuk2025](@citet) gives combinatorial identities that
  can serve as cross-checks for the rectangular formulas.
* **Finite fields.** Bit-sliced permanents over ``\mathbb{F}_3`` via ``\mathbb{F}_2``
  arithmetic [Scheinerman2024](@cite).
* **Applications and workloads.** Boson sampling [CliffordClifford2024, Morse2024](@cite)
  and the distribution of permanents over random-matrix ensembles, computed on GPUs
  [Rivin2026](@cite).
* **Approximation.** Randomised approximation (FPRAS) of nonnegative permanents in
  practice [Newman2020](@cite), and approximation for random matrices with small mean
  [KoehlerLeung2026](@cite). The package computes exact or full-precision values only.

## Bibliography

```@bibliography
*
```

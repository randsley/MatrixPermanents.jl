# Randomised permanent estimator (Gurvits / Glynn sampling)

Status (2026-12-12): **square matrices done** (`src/estimate.jl`, exported as
`permanent_estimate`, commit d4e2921; in NEWS.md under "Unreleased", so it ships with
the next release). Next steps, in order of value:

1. **Repeated rows or columns** (see Later): the largest gain, for bunched
   boson-sampling outputs.
2. **Rectangular matrices** (see Open questions); refused with a message for now.
3. **Data-dependent stopping** with an empirical Bernstein bound (Maurer & Pontil 2009),
   so `atol` need not use the worst-case Hoeffding count.
4. Positive semidefinite matrices, nonnegative matrices (FPRAS) and a GPU version (see
   Later).

Where it works, measured (10⁶ samples, seed 1, in the Performance tutorial): near the
identity, I + 0.2·G/√n, the standard error is 0.1 % at n = 24 (estimate 1.23607 ±
0.00144 against the exact 1.23590) and 0.3 % at n = 60, in a fraction of a second. For
a Gaussian G/√n at n = 20 it is 2.3e-4 against a permanent of 3.7e-7: useless, as the
additive error predicts. The guaranteed `bound` is typically 10²–10⁴ times the standard
error.

Decisions taken in the implementation, against the design below:
* No `Random`/`LinearAlgebra` dependency: a built-in xoshiro256++ (checked against
  `Random.Xoshiro` from the same state in the tests) with one stream per block of
  `ESTIMATE_BLOCK` samples, a `seed` keyword instead of `rng` (the seed is returned;
  without one it is drawn from the clock), and a vectorised per-sample product (eight
  samples share each column load) instead of BLAS: 6.5e6 samples/s at n = 20, 6e5 at
  n = 100, one thread.
* Rows are scaled by powers of two (exact; a constant factor on every sample) so the
  products stay in `Float64` range for large n.
* `bound` uses R = min(‖A‖₂ⁿ, Π‖row‖₁), with ‖A‖₂ bounded above via λ_max(AᴴA) ≤
  (tr (AᴴA)^p)^{1/p}, p = 2^Q by repeated squaring (within 1e-5 of the true norm from
  n = 5; 0.3 s at n = 600).
* Rectangular input is refused with a message (open question below).

Originally: **plan, not started.** It came out of Permanents.jl issue #9
("Glynn precision"), which `glynn` and `glynn_precision` there never resolved.

## Why

`permanent` is exact or full precision for every input, and it should stay that way. For
matrices too large for any exact method (dense n ≳ 40, or sparse with a wide frontier),
the only general tool is Gurvits' estimator: draw x uniformly from {±1}ⁿ and average

    X = Π_i x_i · Π_j (A x)_j,        E[X] = per(A),        |X| ≤ ‖A‖₂ⁿ.

This is Glynn's formula with its sum over sign vectors sampled instead of enumerated. It
works for any real or complex matrix, and it gives an **additive** error ±ε‖A‖₂ⁿ after
O(n²/ε²) operations (Gurvits 2005; Aaronson & Hance 2014).

## What is wrong with Permanents.jl's version

* `glynn_precision` stops when two consecutive estimates differ by less than `rtol`.
  That is not an error estimate: two noisy averages can agree by chance.
* It aims for a **relative** error, which needs about Var(X) / (rtol · per(A))² samples.
  The issue's other suggestion, Richardson extrapolation, does not apply: it is for
  errors that shrink smoothly with step size, and Monte Carlo noise does not.
* Smaller things: `niter` becomes a float after the first growth step, and every sample
  allocates.

## Measurements (prototype, 10⁶ samples, one thread)

The prototype is the `gurvits` function below: batched, sign matrix times A with BLAS.

| Matrix | n | \|per\| | actual error | standard error | samples for 1% rel. error |
|---|---|---|---|---|---|
| Haar unitary | 16 | 3.0e-5 | 8.7e-5 | 5.3e-5 | 3e10 |
| Haar unitary | 24 | 1.1e-7 | 8.8e-6 | 1.1e-5 | 1e14 |
| 12×12 block of a 50-mode Haar unitary, × √(50/12) | 12 | 3.0e-3 | 4.6e-4 | 3.6e-4 | 1.4e8 |
| all-ones / n | 20 | 2.3e-8 | 9.9e-7 | 1.3e-6 | 3e13 |
| rand(0,1), divided by its operator norm | 20 | 1.5e-8 | 6.3e-7 | 8.0e-7 | 3e13 |

* The sample standard error matches the actual error in every case, so it is the right
  thing to report.
* Relative error is out of reach wherever exact methods still run: `permanent` does
  n = 24 in about 0.03 s.
* Throughput is about 10⁷ samples per second at n = 20 (0.05–0.13 s per 10⁶).

## Design (as planned; the Status section lists what the implementation changed)

1. **A separate function.** `permanent_estimate(A; nsamples, rng = Random.default_rng(),
   threads = true)` returning a named tuple `(estimate, stderr, bound, nsamples)`. It is
   not a `method` of `permanent`, so the exactness promise of `permanent` stays true.
   Square matrices first; see the open questions for rectangular ones.
2. **Batched sampling.** Draw a block of B sign vectors X (n × B, B ≈ 4096) and compute
   Y = A X with `mul!` (BLAS 3). For each column k, take Π_i X[i,k] · Π_j Y[j,k], and
   accumulate the sum and the sum of |·|² in Float64 / ComplexF64.
3. **Deterministic threading.** Split the samples into fixed blocks independent of the
   thread count. Block b uses its own generator (for example `Xoshiro` seeded from one
   `rand(rng, UInt64)` drawn up front, plus b), and the block sums are added in block
   order. This keeps the package rule of bitwise-identical results for any number of
   threads, including `threads = false`.
4. **Error reporting.**
   * `stderr`: the sample standard error, with real and imaginary parts treated together
     as √(Var / N).
   * `bound`: the Hoeffding half-width for a confidence level `conf` (default 0.99):
     ‖A‖₂ⁿ · √(2 log(2/δ) / N) for each of the real and imaginary parts, with δ = 1 − conf
     (split over the two parts when complex). Compute ‖A‖₂ⁿ in the log domain, as
     `src/bounds.jl` does for the existing bounds.
   * An optional target `atol`: then N is chosen up front from the Hoeffding bound (no
     data-dependent stopping, so the bound stays valid). A data-dependent stopping rule
     can come later, with an empirical Bernstein bound (Maurer & Pontil 2009).
   * No `rtol`. The docstring says why, with the table above.
5. **Input types.** Float and complex inputs. Integer and rational inputs are converted
   to Float64, since the result is approximate anyway. `BigFloat` is refused.

## Tests (done, in `test/runtests.jl`, testset "permanent_estimate")

* Unbiasedness: for n = 4–14 and fixed seeds, |estimate − permanent(A)| ≤ 5 · stderr,
  for real, complex, nonnegative and unitary matrices.
* Coverage: across 200 seeds on a 10 × 10 matrix, the `bound` interval contains the
  exact value in at least 99% of runs, and the ±2·stderr interval in about 95%.
* Reproducibility: identical results with `threads = false` and on 1, 2 and 8 threads.
* Edge cases: 1 × 1, a zero row (the estimate is exactly 0), and the Hoeffding bound
  not overflowing for ‖A‖₂ ≫ 1 and n = 200.

## Later (separate PRs)

* **Repeated rows or columns** (Aaronson & Hance 2014): sample over the distinct rows,
  with a much smaller bound for bunched boson-sampling outcomes. It can reuse the
  multiset detection in `src/structured.jl`.
* **Positive semidefinite matrices** (Chakhmakhchyan, Cerf & García-Patrón 2017): an
  estimator whose error can be exponentially smaller there.
* **Nonnegative matrices**: an FPRAS gives relative error, which Gurvits cannot.
  Permanents.jl's `positive_entry` (Huber–Law style rejection sampling) is a starting
  point; Newman (2020) is already in the references.
* A GPU version through the KernelAbstractions extension: the batch product maps
  directly to the device.

## Open questions

* Rectangular m × n: pad to square ([A; J] / (n − m)!) or use the rectangular Glynn
  formula already in `src/formulas.jl`. Padding increases ‖A‖₂, so the bound gets worse.
* ~~Name~~: `permanent_estimate` (decided 2026-12-11).

## Prototype

```julia
using LinearAlgebra, Random
function gurvits(A, N; rng = Xoshiro(1), B = 4096)
    n = size(A, 1); T = eltype(A)
    s = zero(T); s2 = 0.0; done = 0
    X = Matrix{Float64}(undef, n, B); Y = Matrix{T}(undef, n, B)
    while done < N
        b = min(B, N - done)
        rand!(rng, X, (-1.0, 1.0))
        mul!(Y, A, X)
        @inbounds for k in 1:b
            v = one(T); sg = 1.0
            for i in 1:n; v *= Y[i, k]; sg *= X[i, k]; end
            v *= sg
            s += v; s2 += abs2(v)
        end
        done += b
    end
    m = s / N
    return m, sqrt(max(s2 / N - abs2(m), 0) / (N - 1))
end
```

## References

* L. Gurvits, *On the complexity of mixed discriminants and related problems*, MFCS 2005,
  LNCS 3618, 447–458. [doi:10.1007/11549345_39](https://doi.org/10.1007/11549345_39)
* S. Aaronson and T. Hance, *Generalizing and derandomizing Gurvits's approximation
  algorithm for the permanent*, Quantum Inf. Comput. 14 (2014).
  [doi:10.26421/qic14.7-8-1](https://doi.org/10.26421/qic14.7-8-1)
* L. Chakhmakhchyan, N. J. Cerf and R. García-Patrón, *Quantum-inspired algorithm for
  estimating the permanent of positive semidefinite matrices*, Phys. Rev. A 96, 022329
  (2017). [doi:10.1103/PhysRevA.96.022329](https://doi.org/10.1103/PhysRevA.96.022329)
* D. G. Glynn, *The permanent of a square matrix*, European J. Combin. 31 (2010).
  [doi:10.1016/j.ejc.2010.01.010](https://doi.org/10.1016/j.ejc.2010.01.010)
* A. Maurer and M. Pontil, *Empirical Bernstein bounds and sample variance
  penalization*, COLT 2009. [arXiv:0907.3740](https://arxiv.org/abs/0907.3740)

All checked with scite (2026-12-08): they exist, with no retractions or notices.

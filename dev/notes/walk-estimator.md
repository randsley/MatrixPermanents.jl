# Mann's walk estimator: measurements

`permanent_estimate(A; method = :walk)` (src/walk.jl), from R. L. Mann, *Fast
algorithms for permanents of permutationally-dominant matrices*, arXiv:2611.33485v1
(24 Nov 2026, preprint). Statements checked against the paper text on 2026-12-13:
Definition 2 (the walk), Lemma 4 (`E[X] = log Z`, `E|X|² ≤ n²(μ²+1)/(4(μ²−1)²)`,
`μ/(μ−1)` expected steps), Theorem 5 (`N = ⌈6n²ε⁻²(μ²+1)/(μ²−1)²⌉`).

## The sample count

The plan's draft noted that Theorem 5's `N` and Lemma 4's bound "disagree by a factor
of 4". They do not: Theorem 5 applies Chebyshev at deviation `ε/2`, not `ε`, so
`Pr[|X̂ − log Z| ≥ ε/2] ≤ 4E|X|²/(Nε²) ≤ 1/6` needs exactly
`N = 6n²ε⁻²(μ²+1)/(μ²−1)²`. Deviation `ε/2` in the log gives relative error
`e^{ε/2} − 1 ≤ ε`. The package uses the same Chebyshev step at a confidence `conf`,
`N = ⌈4E|X|²/(δ ε²)⌉` with `δ = 1 − conf`, which is Theorem 5 at `conf = 5/6`.

## Accuracy (test suite, n = 16, 2000 samples per run, 500 seeds)

| μ | real: within 4 s.e. | complex: within 4 s.e. | measured E\|X\|² | Lemma 4 bound |
|---:|---:|---:|---:|---:|
| 1.1 | 500/500 | 500/500 | 6.0 (real), 6.9 (complex) | 3207 |
| 1.25 | 500/500 | 500/500 | 4.1, 4.7 | 518 |
| 1.5 | 500/500 | 500/500 | 2.6, 2.8 | 133 |
| 2 | 500/500 | 500/500 | 1.3, 1.4 | 35.6 |
| 4 | 498/500 | 500/500 | 0.30, 0.31 | 4.8 |

## Run time as μ → 1 (n = 25, one thread, AMD Ryzen 9 5900HX, Julia 1.13.5)

Random non-negative matrices scaled to dominance exactly μ.

| μ | 10⁶ samples | standard error of log per | N for rtol = 0.01 at conf = 5/6 | time for that N |
|---:|---:|---:|---:|---:|
| 1.02 | 494 ms | 0.0034 | 4.7e10 | ≈ 6.4 hours |
| 1.05 | 206 ms | 0.0032 | 7.5e9 | ≈ 26 min |
| 1.1 | 107 ms | 0.0029 | 1.9e9 | ≈ 200 s |
| 1.25 | 50 ms | 0.0025 | 3.0e8 | ≈ 15 s |
| 1.5 | 28 ms | 0.0020 | 7.8e7 | ≈ 2.2 s |
| 2 | 17 ms | 0.0014 | 2.1e7 | ≈ 0.4 s |

The time per sample follows `μ/(μ − 1)` and the guaranteed `N` follows
`1/(μ − 1)²`, so the guaranteed cost grows as `1/(μ − 1)³`. The default floor
`WALK_MU_MIN = 1.25` keeps a 1 % guarantee in seconds at n = 25. The measured standard
error hardly changes with μ: the worst-case bound, not the actual variance, drives the
cost. With `nsamples` given instead of `rtol`, μ down to about 1.05 (`mumin = 1.05`) is
practical when the standard error is the only error reported.

---
title: 'MatrixPermanents.jl: fast, exact and structure-aware matrix permanents in Julia'
author: 'Nigel Randsley'
date: 11 December 2026
abstract: |
  The permanent of a square matrix is #P-hard to compute. It counts perfect matchings
  and gives the amplitudes of linear-optical networks, which makes it the core of
  boson-sampling simulations. We present MatrixPermanents.jl, a dependency-free Julia
  package that computes permanents of square and rectangular matrices of any numeric
  type. Results are exact for integer, rational and Gaussian-integer inputs, using
  wrapping 64/128-bit or multi-modular arithmetic. A wrong value is never returned
  silently. The package is competitive with the fastest dense codes for floating-point
  inputs. A calibrated cost model chooses among Ryser, Nijenhuis–Wilf and Glynn series,
  block decomposition, a multiset series for repeated rows or columns, a frontier
  dynamic programme for sparse and banded matrices, and a matching dynamic programme on
  tree decompositions for tree-like sparse matrices. For nonnegative floating-point
  matrices with repeated columns, where the alternating Ryser and Glynn sums can lose
  every digit, it uses a cancellation-free dynamic programme over class counts that
  keeps relative errors near 1e-13 up to n = 400, and square floating-point matrices are
  scaled exactly by powers of two so that columns of very different scales do not cancel.
  Results are bitwise reproducible
  across thread counts, and an optional KernelAbstractions extension runs the exact
  kernels on GPUs. On an Apple M1, a 28 × 28 Float64 permanent takes 0.18 s on 8
  threads, 1.7× faster than the fastest other package measured, and exact 0/1
  permanents are computed where all compared floating-point and fixed-width codes fail.
  Worked examples from boson sampling, chemistry, statistical physics, statistics and
  forensic genetics are checked against published, closed-form and brute-force results.
keywords: [permanent, Julia, boson sampling, exact arithmetic, multi-modular arithmetic, GPU]
geometry: margin=1in
colorlinks: true
---

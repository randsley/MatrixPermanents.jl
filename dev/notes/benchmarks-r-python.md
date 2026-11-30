# Plan: benchmarks against more Python packages and R

Status (2026-11-30): **done**. Results are in benchmark/results/RESULTS.md and on the
docs Benchmarks page.

## Outcome

* Python (`benchmark/python/run_python.jl`): exqalibur on 1 and 8 threads, SymPy, and
  piquasso in a separate process (`PY_SUITE=piquasso`), because importing piquasso stops
  Numba compiling new functions, which breaks thewalrus.
* exqalibur: `permanent_in` refuses Glynn, so integers use `ptype = "ryser"`. Its
  `int64` arithmetic wraps from n = 26. On the M1, 8 threads are no faster than 1 for
  floating-point input.
* R (`benchmark/r/`): expperm 1.6 runs in `double`. From n = 18 its 0/1 results fail the
  exactness check.
* Repeated rows (`benchmark/python/run_repeated.jl`): `:multiset` beats piquasso with
  multiplicities by 6–10× on 1 thread. From n = 48, piquasso's results with 8 rows × μ
  are wrong (relative error 2.8e2 against a 256-bit reference).
* Measured at n = 28, MatrixPermanents is the fastest of all packages for every kind of
  input.

## Candidates (surveyed 2026-11-29)

| Package | Language | What it offers | Decision |
|---|---|---|---|
| exqalibur 1.4.2 (Quandela; Perceval's compiled backend) | Python/C++ | `permanent_fl`, `permanent_cx`, `permanent_in`; Glynn or Ryser (`ptype`); multithreaded (Glynn by default on 1–2 threads, Ryser otherwise) | add; macOS arm64 wheel exists |
| piquasso 7.2.2 (Budapest Quantum Computing Group) | Python/C++ | `permanent_cpp(matrix, row_mult, col_mult)`: BB/FG (Glynn) with an n-ary Gray code over row/column multiplicities (Morse et al. 2024), complex input | add, plus a repeated-rows table against `:multiset`; arm64 wheel exists |
| SymPy 1.14 | Python | `Matrix.per()`, exact, pure Python | add for exact integers at small n |
| permanent 2.0.0 (PyPI) | Python | — | skip: no arm64 wheel, sdist fails to build |
| quandelibc | Python/C++ | — | skip: superseded by exqalibur, no arm64 wheel |
| expperm 1.6 (CRAN, 2019) | R/Rcpp | only the pure-R `ryser()` returns the permanent (attribute); like `ryser_cpp` it also accumulates an n×n expected permutation matrix, O(n²) per term | add (option 1), labelled as doing extra work |
| other CRAN packages | R | none compute matrix permanents | note on the Benchmarks page |

Unverified until installed: exqalibur's integer type (likely 64-bit, so it may
overflow like Permanents.jl) and whether piquasso uses threads.

## Steps

1. **Python.** Pin exqalibur, piquasso and SymPy in `benchmark/python/CondaPkg.toml`.
   In `run_python.jl`, add implementations:
   * exqalibur on 1 thread and on all threads;
   * piquasso;
   * SymPy for the exact kinds only.

   Input conversion (e.g. to complex for piquasso, to a SymPy Matrix) happens outside
   the timed call. Results go through the existing correctness checks.
2. **R.** Create `benchmark/r/`:
   * `install.R` installs the pinned CRAN expperm into a git-ignored library under
     `benchmark/external/`;
   * `run_r.jl` writes each matrix once (`%.17g`) and runs Rscript, which times
     `ryser(A, return.permanent = TRUE)` in-process with the same repetition policy and
     a time budget;
   * results go to `results/r.csv` and the machine description to `machine_r.toml`.
3. **Repeated-rows table.** Complex matrices with t distinct rows, n = 20…60. Compare
   `:multiset` (and `:auto`) against piquasso with multiplicities and the dense methods.
   This is the first benchmark of a structure-aware method against another package.
4. **Report and docs.**
   * In `report.jl`: new columns, machine and version rows, the R section (with the
     expperm caveat and the note on CRAN), and the repeated-rows section.
   * Add DOI-checked `refs.bib` entries for the Perceval and Piquasso papers.
   * Add the new steps to `run_all.sh`.

## Effort

About half a day to build, plus 1–2 h of benchmark runs.

#!/usr/bin/env bash
# Reproduce all benchmarks, tables and plots. Run from the repository root:
#
#     benchmark/run_all.sh
#
# BENCH_NS (default 16:2:28) and BENCH_MAX_SECONDS (default 120) are honoured.
# Runs are sequential so the implementations never compete for cores. Close other
# heavy applications first.
set -euo pipefail
cd "$(dirname "$0")/.."
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark/python -e 'using Pkg; Pkg.instantiate(); using CondaPkg; CondaPkg.resolve()'
benchmark/superman/build.sh
julia --project=benchmark -t auto benchmark/run_julia.jl
julia --project=benchmark/python -t 1 benchmark/python/run_python.jl
julia --project=benchmark benchmark/superman/run_superman.jl
julia --project=benchmark benchmark/report.jl

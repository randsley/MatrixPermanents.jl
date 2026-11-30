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
Rscript benchmark/r/install.R
julia --project=benchmark -t auto benchmark/run_julia.jl
julia --project=benchmark/python -t 1 benchmark/python/run_python.jl
PY_SUITE=piquasso julia --project=benchmark/python -t 1 benchmark/python/run_python.jl
julia --project=benchmark/python -t auto benchmark/python/run_repeated.jl
julia --project=benchmark benchmark/r/run_r.jl
julia --project=benchmark benchmark/superman/run_superman.jl
if [ "$(uname)" = Darwin ]; then                 # Apple GPU via Metal.jl
    julia --project=benchmark/gpu -e 'using Pkg; Pkg.instantiate()'
    BENCH_KINDS=Int01,BigInt julia --project=benchmark/gpu benchmark/gpu/run_metal.jl
fi
julia --project=benchmark benchmark/report.jl

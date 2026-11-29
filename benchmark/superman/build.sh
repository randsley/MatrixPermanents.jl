#!/usr/bin/env bash
# Fetch and build the CPU (OpenMP) mode of SUperman (Elbek, Taşyaran, Uçar & Kaya,
# Comput. Phys. Commun. 321, 110027, 2026; https://github.com/SU-HPC/superman, MIT).
#
#     benchmark/superman/build.sh
#
# Clones a pinned commit into benchmark/external/superman (git-ignored) and builds
# build/SUPerman with CMake. No CUDA or MPI is needed: SUperman's CMakeLists only enables
# them when found. A GCC with OpenMP is required (SUperman uses variable-length arrays and
# `-fopenmp`); set CXX to choose one, otherwise the newest Homebrew/system g++-NN is used.
# SUperman officially supports Linux only; this script also works on macOS with Homebrew
# GCC (`brew install gcc gmp cmake`).
set -euo pipefail
cd "$(dirname "$0")/.."

COMMIT=27dfe629fb2170a6c7b41b9382a4c264e1142927   # SU-HPC/superman main, 2026-03-17
DIR=external/superman

if [ ! -d "$DIR/.git" ]; then
    mkdir -p external
    git clone https://github.com/SU-HPC/superman.git "$DIR"
fi
git -C "$DIR" fetch --quiet origin "$COMMIT" 2>/dev/null || true
git -C "$DIR" checkout --quiet "$COMMIT"

if [ -z "${CXX:-}" ]; then
    for v in 16 15 14 13 12 11; do
        if command -v "g++-$v" >/dev/null; then CXX=$(command -v "g++-$v"); CC=$(command -v "gcc-$v"); break; fi
    done
fi
CXX=${CXX:-g++}
CC=${CC:-gcc}
"$CXX" --version | head -1
"$CXX" --version | grep -qi "clang" && { echo "error: $CXX is clang; SUperman needs GCC (set CXX)"; exit 1; }

PREFIX=()
command -v brew >/dev/null && PREFIX=(-DCMAKE_PREFIX_PATH="$(brew --prefix)")
cmake -S "$DIR" -B "$DIR/build" -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_C_COMPILER="$CC" "${PREFIX[@]}"
cmake --build "$DIR/build" -j
echo "built $(pwd)/$DIR/build/SUPerman"

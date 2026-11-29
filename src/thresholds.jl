# Tuning constants for `method = :auto` and for multithreading.
#
# The values were calibrated on an Apple M1 (8 cores, Julia 1.13) with
# `benchmark/calibrate.jl`, which times every method on every element-type class across
# sizes and fits the constants below. To re-tune on another machine, run
#
#     julia --project=benchmark -t auto benchmark/calibrate.jl
#
# and paste the printed constants here. Correctness never depends on them: each
# method is exact (or equally accurate) at every size, and the constants only decide
# which method is fastest.

# Cost model, in "units" of one element update or multiply in the Gray-code loop. A
# Gray method costs GRAY_SETUP_COST + steps·(GRAY_STEP_COST + m) + (multiplied steps)·m.
# The naive expansion costs NAIVE_SCAN_COST per column scanned.
const NAIVE_SCAN_COST = 13.4
const GRAY_SETUP_COST = 1000.0
const GRAY_STEP_COST = 37.0

# Relative per-unit cost of the exact integer kernels by accumulator width (Int64 = 1).
# INT128_SPLIT_COST applies when the split-word (lane) kernel is usable, i.e. rows with
# small absolute sums; INT128_COST is the plain wrapping Int128 kernel. BIGINT_COST is
# measured for entries of about 70 bits and is only a coarse guide: GMP cost grows with
# operand size, but BigInt is chosen only when no machine word suffices anyway.
const INT128_SPLIT_COST = 1.0
const INT128_COST = 2.2
const BIGINT_COST = 75.0

# Gray-code series are split into ≥ 2^MIN_BLOCK_BITS-term blocks, at most
# 2^MAX_BLOCKS_LOG2 blocks. A series shorter than 2^(MIN_BLOCK_BITS+1) terms runs in a
# single block on the calling thread. On the M1 the measured crossover sits between 12
# and 13 depending on the run, so the conservative value is used.
const MIN_BLOCK_BITS = 13
const MAX_BLOCKS_LOG2 = 9

# Largest Gray-code length (in bits) the dense exponential methods accept.
const MAX_GRAY_BITS = 62

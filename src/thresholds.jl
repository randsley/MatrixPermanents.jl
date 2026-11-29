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
# small absolute sums; INT128_COST is the plain wrapping Int128 kernel. BIGINT_COST
# (GMP, measured for entries of about 70 bits) applies only beyond the modular prime
# table, where no other exact kernel remains.
const INT128_SPLIT_COST = 1.0
const INT128_COST = 2.2
const BIGINT_COST = 75.0

# Multi-modular wide tier with K 31-bit primes (K a multiple of 4): cost per unit
# ≈ MOD_BASE_COST + MOD_LANE_COST·K. Fitted for K = 8…168 on 20×20 Glynn.
const MOD_BASE_COST = 9.0
const MOD_LANE_COST = 0.68

# Gray-code series are split into ≥ 2^MIN_BLOCK_BITS-term blocks, at most
# 2^MAX_BLOCKS_LOG2 blocks. A series shorter than 2^(MIN_BLOCK_BITS+1) terms runs in a
# single block on the calling thread. On the M1 the measured crossover sits between 12
# and 13 depending on the run, so the conservative value is used.
const MIN_BLOCK_BITS = 13
const MAX_BLOCKS_LOG2 = 9

# Largest Gray-code length (in bits) the dense exponential methods accept.
const MAX_GRAY_BITS = 62

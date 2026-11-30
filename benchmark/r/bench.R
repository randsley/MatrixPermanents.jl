# Time expperm::ryser(A, return.permanent = TRUE) on one matrix, in-process, with the
# repetition policy of benchmark/common.jl: up to 100 runs / 10 s for calls under 1 s,
# best of two under 30 s, otherwise one run. Called by run_r.jl:
#
#     Rscript bench.R <R library> <matrix file> <Float64|ComplexF64|Int01>
#
# The matrix file has n rows of n space-separated entries (%.17g); complex matrices
# have 2n rows: the real parts, then the imaginary parts. Prints
# "VALUE <re> <im>" and "TIME <seconds>" (the minimum).
args <- commandArgs(trailingOnly = TRUE)
.libPaths(c(args[1], .libPaths()))
suppressPackageStartupMessages(library(expperm))
M <- as.matrix(read.table(args[2]))
dimnames(M) <- NULL
A <- if (args[3] == "ComplexF64") {
  n <- ncol(M)
  complex(real = M[1:n, ], imaginary = M[(n + 1):(2 * n), ])
} else M
if (args[3] == "ComplexF64") dim(A) <- c(n, n)
per <- function() attr(ryser(A, return.permanent = TRUE), "permanent")
now <- function() as.numeric(Sys.time())
t0 <- now(); v <- per(); best <- now() - t0
if (best < 1) {
  t_end <- now() + 10
  for (i in 1:99) {
    if (now() > t_end) break
    t0 <- now(); per(); best <- min(best, now() - t0)
  }
} else if (best < 30) {
  t0 <- now(); per(); best <- min(best, now() - t0)
}
v <- as.complex(v)
cat(sprintf("VALUE %.17g %.17g\n", Re(v), Im(v)))
cat(sprintf("TIME %.9g\n", best))

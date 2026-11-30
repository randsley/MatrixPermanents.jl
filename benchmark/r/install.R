# Install the pinned CRAN package expperm (and its dependency Rcpp) into a private
# library, benchmark/external/R-lib (git-ignored):
#
#     Rscript benchmark/r/install.R
#
# expperm 1.6 (Powell, 2019) is the only CRAN package found that returns a matrix
# permanent (survey of 2026-11-29; see dev/notes/benchmarks-r-python.md).
lib <- file.path(dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE)))),
                 "..", "external", "R-lib")
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
lib <- normalizePath(lib)
options(repos = c(CRAN = "https://cloud.r-project.org"))
if (!requireNamespace("Rcpp", lib.loc = lib, quietly = TRUE)) {
  install.packages("Rcpp", lib = lib)
}
version <- "1.6"
have <- tryCatch(as.character(packageVersion("expperm", lib.loc = lib)), error = function(e) "")
if (have != version) {
  urls <- c(sprintf("https://cloud.r-project.org/src/contrib/expperm_%s.tar.gz", version),
            sprintf("https://cloud.r-project.org/src/contrib/Archive/expperm/expperm_%s.tar.gz", version))
  ok <- FALSE
  for (u in urls) {
    ok <- tryCatch({
      install.packages(u, repos = NULL, type = "source", lib = lib)
      as.character(packageVersion("expperm", lib.loc = lib)) == version
    }, error = function(e) FALSE, warning = function(w) FALSE)
    if (ok) break
  }
  if (!ok) stop("could not install expperm ", version)
}
cat("expperm", as.character(packageVersion("expperm", lib.loc = lib)), "in", lib, "\n")

# prep_fed.R -- Federal Reserve monthly yield curves from the R package fds (Shang and Hyndman).
# FedYieldcurve: monthly yields at maturities of 3, 6, 12, 60, 84 and 120 months, January 1982 to June 2009.
# Output: fed_diff.csv (first differences, one row per month, 329 x 6) and fed_grid.csv (maturities in months).
suppressPackageStartupMessages(library(fds))
here <- tryCatch(dirname(normalizePath(sys.frame(1)$ofile)), error = function(e) ".")
Y <- t(FedYieldcurve$y)                                   # months x maturities
write.table(diff(Y), file.path(here, "fed_diff.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
write.table(as.numeric(FedYieldcurve$x), file.path(here, "fed_grid.csv"), row.names = FALSE, col.names = FALSE)
cat("months", nrow(Y), "maturities", ncol(Y), "\n")

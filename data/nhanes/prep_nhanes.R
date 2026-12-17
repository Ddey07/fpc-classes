# prep_nhanes.R -- subject-level average daily activity curves from NHANES 2003-06 (rnhanesdata files)
# Criteria (Leroux et al. 2019): PAXCAL==1, PAXSTAT==1, wear >= 600 min/day, >= 3 such days, age >= 20.
# Output: log(1+count) averaged over good days and wear minutes, window 07:00-22:00 (900 min),
# aggregated to 15-, 30- and 60-min grids (complete rows kept). CSV files in out/. Run from data/nhanes/.
suppressPackageStartupMessages(library(data.table))
# Download the processed NHANES 2003-06 files of Leroux et al. (2019) from the rnhanesdata repository if absent.
base <- "https://raw.githubusercontent.com/andrew-leroux/rnhanesdata/master/data/"
for (f in c("PAXINTEN_C", "PAXINTEN_D", "Flags_C", "Flags_D", "Covariate_C", "Covariate_D")) {
  if (!file.exists(paste0(f, ".rda"))) download.file(paste0(base, f, ".rda"), paste0(f, ".rda"), mode = "wb")
}
dir.create("out", showWarnings = FALSE)
res <- list()
for (w in c("C", "D")) {
  load(sprintf("PAXINTEN_%s.rda", w)); load(sprintf("Flags_%s.rda", w)); load(sprintf("Covariate_%s.rda", w))
  P <- get(sprintf("PAXINTEN_%s", w)); Fl <- get(sprintf("Flags_%s", w)); Cov <- get(sprintf("Covariate_%s", w))
  keep <- P$PAXCAL == 1 & P$PAXSTAT == 1
  P <- P[keep, ]; Fl <- Fl[keep, ]
  A <- as.matrix(P[, paste0("MIN", 1:1440)]); W <- as.matrix(Fl[, paste0("MIN", 1:1440)])
  wear <- rowSums(W, na.rm = TRUE); good <- wear >= 600
  A <- A[good, ]; W <- W[good, ]; seqn <- P$SEQN[good]
  L <- log1p(A); L[W != 1] <- NA
  ids <- unique(seqn); ndays <- table(seqn)
  ids <- ids[ndays[as.character(ids)] >= 3]
  age <- Cov$RIDAGEYR[match(ids, Cov$SEQN)]; ids <- ids[!is.na(age) & age >= 20]
  M <- t(sapply(ids, function(i) colMeans(L[seqn == i, , drop = FALSE], na.rm = TRUE)))
  res[[w]] <- data.frame(SEQN = ids, wave = w, M)
  cat("wave", w, ": subjects", length(ids), "\n")
}
X <- rbind(res$C, res$D)
Mfull <- as.matrix(X[, -(1:2)])
win <- 421:1320                                   # 07:00-22:00
Mw <- Mfull[, win]
cat("subjects total:", nrow(Mw), " NA fraction in window:", mean(is.na(Mw)), "\n")
agg <- function(M, m) t(apply(M, 1, function(r) tapply(r, rep(seq_len(ncol(M) / m), each = m), mean, na.rm = TRUE)))
for (m in c(15, 30, 60)) {
  G <- agg(Mw, m); ok <- rowSums(!is.finite(G)) == 0
  cat("grid", m, "min: complete subjects", sum(ok), "of", nrow(G), "\n")
  write.table(G[ok, ], sprintf("out/curves_%dmin.csv", m), sep = ",", row.names = FALSE, col.names = FALSE)
  write.csv(data.frame(SEQN = X$SEQN[ok], wave = X$wave[ok]), sprintf("out/subjects_%dmin.csv", m), row.names = FALSE)
}
cat("saved\n")

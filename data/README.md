# data

Download and preparation scripts for the four public data sets. Nothing is stored here: each script downloads its source
and writes the curve matrices next to itself (rows are curves, comma separated, no header). Run each script from its own
folder; `../run_fast.sh` does all four.

| Folder | Script | Source | Output used by the analyses |
|---|---|---|---|
| `nhanes/` | `prep_nhanes.R` | rnhanesdata repository (Leroux et al., 2019), files `PAXINTEN_*`, `Flags_*`, `Covariate_*` for waves C and D | `out/curves_30min.csv` (4,737 x 30) |
| `cgm/` | `prep_cgm.py` | figshare 20444397 (Zhao et al., 2023), `data.zip` | `cgm_days_30min.csv` (1,226 x 48), `cgm_days_ids.csv` |
| `bbk/` | `prep_bbk.py` | Deutsche Bundesbank, series `BBSIS.M.I.ZST.ZI.EUR.S1311.B.A604.R{01..10}XX.R.A.A._Z._Z.A` | `logret_1980_2004.csv` (293 x 10) |
| `fed/` | `prep_fed.R` | R package fds, `FedYieldcurve` | `fed_diff.csv` (329 x 6), `fed_grid.csv` |

Units: NHANES, log(1 + activity count per minute) averaged within 30-minute bins (07:00 to 22:00, 30 columns);
glucose, mg/dL in 30-minute bins over 24 hours (48 columns; `cgm_days_ids.csv` gives participant id, diabetes type and
date of each row); Bundesbank, monthly log returns of zero-coupon yields at 1 to 10 years (10 columns); Federal Reserve,
monthly first differences of yields in percentage points at the maturities (months) in `fed_grid.csv` (6 columns).

NHANES: PAXCAL = PAXSTAT = 1, at least 600 minutes of wear on at least three days, age 20 or older; log(1 + count) with
non-wear set to missing, averaged over valid days, window 07:00 to 22:00, 30-minute bins, complete rows kept.
Glucose: participant-day curves on the 24 hour clock in 15-minute bins (at most four missing bins, interpolated), then
averaged to 30 minutes. The analysis centers the curves within diabetes type.

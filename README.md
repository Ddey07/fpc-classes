# fpc-classes

Code for the paper **"Testing Nested Classes of Covariance for the Interpretation of Functional Principal Components"**
by Debangan Dey, Rahul Ghosal, Sara Hunsberger and Vadim Zipunnikov.

Functional principal components are usually read in one of three ways:

- as single shapes (overall level, early-versus-late contrast);
- as weighted sums of shapes (a shift in timing);
- by comparing shapes across studies.

Each reading holds when the covariance belongs to one of three nested classes:

- the sign-change class;
- the Chebyshev class;
- the oscillatory (totally positive) class.

The repository contains the tests of these classes, the four simulation studies, and the analyses of the four public
data sets in the paper.

The code is plain Python with numpy, scipy and matplotlib. Two of the data preparation scripts use R.

## Contents

```
data/                   download and preparation scripts for the four public data sets (no data are stored here)
  nhanes/prep_nhanes.R  NHANES 2003-2006 accelerometry (processed files of Leroux et al., 2019)
  cgm/prep_cgm.py       Shanghai type 1 and type 2 diabetes glucose monitoring data (Zhao et al., 2023)
  bbk/prep_bbk.py       Bundesbank zero-coupon yields, 1 to 10 years (as in Lord and Pelsser, 2007)
  fed/prep_fed.R        Federal Reserve yields from the R package fds
simulations/
  study1/               study 1: all tests, 18 designs, 12 to 96 grid points, observation schemes (Slurm)
  study2/               study 2: tests at fixed spacings in time, designs with nearly tied eigenvalues (Slurm)
  study3/               study 3: power of the Chebyshev confirmation at every lag on 48 points (runs locally, about 20 s)
  study4/               study 4: all tests on the same data sets, the class report (Slurm, or Grace at Texas A&M)
  summaries/            the per-scenario summaries of the four studies, from which the tables and figures are made
analysis/
  data_analysis.py      class report of the four data sets (Table 2, Figure 4, Supplementary Figure S6)
  interior.py           confirmation of the interior of the oscillatory class for the yield curves (Supplementary Table S2)
  margins.py            oscillation margins of common kernels (Supplementary Table S1)
  counterexample.py     the 8-point example of Supplementary Section S9 (Supplementary Table S13)
figures_tables/
  paper_figs.py         Figures 2 and 3, Supplementary Figures S1 to S6
  fig_motivation.py     Figure 1
  fig_ladder.py         Figure 4
  make_sim_tables.py    Supplementary Tables S3, S5 to S9, S11, S12 (LaTeX)
  text_tables.py        Table 2, Supplementary Tables S4 and S10 (printed)
run_fast.sh             the quick route below, in one script
```

The test functions are in `simulations/study4/simlib.py`. Each study folder keeps the exact library version it was run
with, so that each study can be rerun as it was.

## Requirements

- Python 3.10 or later with numpy, scipy, matplotlib, and pandas, openpyxl and xlrd (`pip install -r requirements.txt`).
  Checked with Python 3.13, numpy 2.5, scipy 1.18, matplotlib 3.11 and pandas 3.0. The cluster studies ran on Python 3.11.5 with numpy 2.4.
- R 4.x with the packages `data.table` and `fds`, for `data/nhanes/prep_nhanes.R` and `data/fed/prep_fed.R`.
- The figures use the Latin Modern fonts when a TeX installation provides them. Otherwise they fall back to DejaVu.

## Quick route: data analyses, tables and figures (about 3 minutes, downloads included)

The simulation tables and figures are built from the saved summaries in `simulations/summaries`. The data analyses
start from the public sources.

```bash
pip install -r requirements.txt
bash run_fast.sh
```

`run_fast.sh` performs these steps:

```bash
# 1. data (downloads about 95 MB; each script writes its curves next to itself)
cd data/nhanes && Rscript prep_nhanes.R && cd ../..       # out/curves_30min.csv, 4,737 curves on 30 points
cd data/cgm    && python prep_cgm.py   && cd ../..       # cgm_days_30min.csv, 1,226 participant-days, 112 participants
cd data/bbk    && python prep_bbk.py   && cd ../..       # logret_1980_2004.csv, 293 months on 10 maturities
cd data/fed    && Rscript prep_fed.R   && cd ../..       # fed_diff.csv, 329 months on 6 maturities

# 2. analyses (B = 999 bootstrap replicates, seed 1)
cd analysis
python data_analysis.py        # -> output/data_results.json   (about 1 minute)
python interior.py             # -> output/interior.json
python margins.py
python counterexample.py
cd ..

# 3. study 3 (Figure 3), then the figures and tables
python simulations/study3/spacing_curve.py
cd figures_tables
python paper_figs.py && python fig_motivation.py && python fig_ladder.py   # -> output/figures/*.pdf
python make_sim_tables.py                                                  # -> output/tables/*.tex
python text_tables.py
```

## Full route: the simulation studies

| Study | Scenarios | Data sets | Cost | Rerun | Summarize |
|---|---|---|---|---|---|
| 1 | 378 | 317,000 | about 530 core-hours | `simulations/study1/cluster/README.md` | `python analyze_results.py <results folder>`, `merge_shards.py --all` gives `summary.csv` |
| 2 | 306 | 279,000 | about 190 core-hours | `simulations/study2/cluster/README.md` | `python analyze_v2.py <results folder> 3` gives `analysis_v2.json` |
| 3 | 8 designs, every lag | 400 per lag | about 20 seconds | `python simulations/study3/spacing_curve.py` | writes `summaries/study3/spacing_curve.json` |
| 4 | 426 | 399,000 | about 1,300 core-hours | `simulations/study4/cluster/README.md` or `README_GRACE.md` | `python analyze_v3.py` gives `summary_v3.csv`, `tests_v3.csv` |

Each cluster study is self-contained:

- copy the study folder to the cluster;
- build the environment (numpy and scipy only);
- run `python check_scenarios.py` to build the scenarios and their true classes;
- submit the Slurm array.

Every shard is checkpointed, so resubmitting the array resumes unfinished work. The statistical results do not
depend on the machine.

The raw per-scenario results are attached to the GitHub release `simulation-results`:

| Study | File | Size |
|---|---|---|
| 1 | `fpc_results_2026-11-19.tgz` | 15 MB |
| 2 | `fpc_results_v2_2026-11-23.tgz` | 27 MB |
| 4 | `fpc_results_v3_2026-12-16.tgz` | 51 MB |

Unpacking one and running the summary script of its study reproduces the files in `simulations/summaries`.

## Where each result comes from

| Paper | Script | Input |
|---|---|---|
| Figure 1 | `figures_tables/fig_motivation.py` | `output/data_results.json` |
| Figure 2 | `figures_tables/paper_figs.py` (`fig_venn`) | none (schematic) |
| Figure 3 | `figures_tables/paper_figs.py` (`fig_cheb_power`) | `summaries/study3/spacing_curve.json` |
| Figure 4, Table 2 | `figures_tables/fig_ladder.py`, `text_tables.py` | `output/data_results.json` |
| Section 5 (size, power, coverage) | `make_sim_tables.py`; `summaries/study4/summary_v3.csv` and `tests_v3.csv` | studies 1, 2, 4 |
| Section 6 | `analysis/data_analysis.py` | the four data sets |
| Supp. Table S1 | `analysis/margins.py` | none |
| Supp. Table S2 | `analysis/interior.py` | Bundesbank and Federal Reserve yields |
| Supp. Tables S3, S5 to S9, S11, S12 | `figures_tables/make_sim_tables.py` | `summaries/study1/summary.csv`, `summaries/study2/analysis_v2.json` |
| Supp. Table S4 | `figures_tables/text_tables.py` | `summaries/study1/truth_table.csv` |
| Supp. Table S10 | `figures_tables/text_tables.py` | `summaries/study2/analysis_v2.json` |
| Supp. Table S13 | `analysis/counterexample.py` | none |
| Supp. Figures S1, S6 | `figures_tables/paper_figs.py` (`fig_classes`, `fig_data`) | `output/data_results.json` |
| Supp. Figure S2 | `figures_tables/paper_figs.py` (`fig_hierarchy`) | none (schematic) |
| Supp. Figures S3 to S5 | `figures_tables/paper_figs.py` (`fig_osc_power`, `fig_osc`) | `summaries/study1/summary.csv` |

## Data sources

All four data sets are public. None of them is redistributed here, and the scripts download them from their sources.

- **NHANES 2003-2006 accelerometry.** Processed files of Leroux et al. (2019), from the
  [rnhanesdata](https://github.com/andrew-leroux/rnhanesdata) repository.
  - Inclusion: adults aged 20 or older with at least three days of at least 10 hours of wear.
  - Curves: log(1 + count) averaged over valid days, in 30-minute bins over 07:00 to 22:00.
  - Data: National Center for Health Statistics.
- **Glucose monitoring.** Shanghai T1DM and T2DM data sets of Zhao et al. (2023), *Scientific Data* 10:35, from
  [figshare 20444397](https://doi.org/10.6084/m9.figshare.20444397).
  - Curves: one per participant-day on a 30-minute grid over 24 hours.
  - The curves are centered within diabetes type, and resampling is by participant.
- **Bundesbank yields.** Monthly Svensson zero-coupon yields at maturities of 1 to 10 years from the
  [Deutsche Bundesbank time series database](https://www.bundesbank.de/en/statistics/time-series-databases).
  - Curves: monthly log returns, January 1980 to June 2004, as in Lord and Pelsser (2007).
- **Federal Reserve yields.** `FedYieldcurve` in the R package [fds](https://CRAN.R-project.org/package=fds)
  (Shang and Hyndman).
  - Curves: first differences of monthly yields at 3, 6, 12, 60, 84 and 120 months, January 1982 to June 2009.

## Citation

Dey, D., Ghosal, R., Hunsberger, S. and Zipunnikov, V. Testing nested classes of covariance for the interpretation of
functional principal components. Manuscript, 2026.

## License

MIT, see `LICENSE`.

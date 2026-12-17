# Simulation study of the class tests: design (19 Nov 2026)

## Questions
1. Do the tests of the three class boundaries hold their level, for two and three components, across grid sizes and sample sizes?
2. Oscillation test: full constraint set against the dyadic subset. Level of both; power of each and of the combination "either rejects at half the level".
3. Does anything change when the curves are not observed on a complete, equally spaced grid?
4. How informative is the class report (coverage and size of the 95% set)?

## Tests run in every replicate (k = 2 and k = 3, same data and bootstrap draws)
| Test | Hypothesis rejected | Statistic and calibration |
|---|---|---|
| 1a S_k confirm | Sigma not in S_k | simultaneous band on eigenvector entries and first differences + eigengaps |
| 1b S_k rule out | Sigma in closure of S_k | band on entries |
| 2a C_k rule out | all normalized consecutive minors >= 0 | min and sum statistics, binding-set recentring, minP |
| 2b C_k confirm | Sigma not in C_k | intersection-union t test + eigengaps; lags g = 1, 2, 4 (rows i, i+g, ..., every offset) |
| 3 O_k rule out, full set | all blocks >= 0 | signed smallest canonical correlation, closed form; two-step bootstrap; min or sum |
| 3 O_k rule out, dyadic set | same, columns at distance 1, 2, 4, ... from the row block | same |

Blocks for test 3: rows consecutive, columns disjoint from the rows, orders 1 to k; order 3 only with columns on both sides of the rows. Rejections are stored at levels 0.01, 0.025, 0.05, 0.10, so the combined test and the class report can be evaluated afterwards. B = 500.

## Factors
- **Covariance designs (18).** Oscillatory or oscillatory plus nugget: squared exponential, Matérn 3/2, OU, OU + nugget, random Green's, AR(2) 0.1. Not oscillatory: Matérn + 0.1 and 0.2 cosine, OU mixture, AR(2) 0.3, SE + trend, level + tilt, level + tilt + wiggle, designed Chebyshev (interior, flat step, dip of 0.5 and 2 steps), periodic. The true class of every design is computed at every grid size (it changes with the grid; see `truth_table.csv`).
- **Grid size p:** 12, 24, 48, 96.  **Curves N:** 100, 300, 1000, 3000.
- **Distribution:** Gaussian; elliptical t with 6 degrees of freedom.
- **Observation scheme:** regular grid; unequally spaced grid (spacing grows about sixfold across the domain; trapezoid weights in the eigenproblem); 10% and 30% of values missing at random; contiguous gaps (half of the curves lose a window of a quarter of the grid). With missing values the covariance is pairwise-complete, each block of test 3 is weighted by the number of curves available for it, and blocks whose statistic is undefined are dropped and counted.

## Arms
| Arm | Scenarios | Designs | p | N | Replicates | Order 3 on the full set |
|---|---|---|---|---|---|---|
| A core, regular, Gaussian | 162 | all 18 | 12, 24, 48 | 300, 1000, 3000 | 1000 (500 at p = 48) | yes |
| B small samples | 36 | all 18 | 12, 24 | 100 | 1000 | yes |
| C fine grid | 20 | 10 | 96 | 1000, 3000 | 300 | no (dyadic only) |
| D heavy tails | 24 | 8 | 24 | 300, 1000, 3000 | 1000 | yes |
| E unequal grid | 48 | 8 kernel designs | 24, 48 | 300, 1000, 3000 | 1000 (500 at p = 48) | at p = 24 |
| F missing values | 72 + 16 | 8 (4 at p = 48) | 24, 48 | 300, 1000, 3000 | 1000 (500 at p = 48) | at p = 24 |

378 scenarios, 317,000 replicates, about 530 core-hours.

## What is reported per scenario (`merge_shards.py --all`)
- True class for k = 2 and k = 3; population minimum of the oscillation statistic on each constraint set (decides whether the scenario is a null for that set).
- Rejection rate at 0.05 of every test; for test 3 also "full or dyadic, each at 0.025".
- C_k confirmation by lag.
- Coverage and average size of the 95% class set, with either constraint set in the oscillatory column.
- Share of undefined blocks (missing-value arms), seconds per replicate.

## Choices built into the code
1. Oscillation test for orders up to 3 only (order-4 blocks are degenerate on the Markov boundary).
2. Resolution = lag-g minors at every offset.
3. One-sided order-2 blocks are kept unscreened; one-sided order-3 blocks are excluded.
4. No kurtosis factor: with one common standard error the decisions do not depend on it (0 differences in 180 decisions against the earlier code).
5. Quadrature weights enter only the eigenproblem; the oscillation test is invariant to them.
6. Not included: the isotonic curve test for order 2 (valid only after screening, mixed power), smoothing-based estimation for sparse curves.

## Checks before release (`check_lib.py`)
Designs and classes identical to the earlier code; oscillation statistics identical to 1e-12; S_k and C_k tests identical on the same bootstrap draws (0 differences in 600 comparisons). Smoke tests of the irregular arms on null designs (p = 24, N = 1000, 80 replicates): oscillation tests rejected at most 5% of the time, no undefined blocks in the sample.

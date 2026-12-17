# Confirmatory run v2: Chebyshev resolution in units of time, and the eigengap condition (23 Nov 2026)

Follows the v1 run of 19 Nov (`cluster_sim/results_2026-11-19/ANALYSIS.md`). Eigenvector tests only (sign-change and Chebyshev);
the oscillation tests are not rerun. Regular grid, Gaussian curves, B = 500.

## Questions
1. **Resolution.** In v1 the coarser Chebyshev confirmation used lags of 2 and 4 grid steps, so its resolution in time changed
   with p. Here the rows are i, i+g, i+2g with g chosen so that the spacing is h/11 of the domain, h = 1, 2, 4
   (p = 12: g = 1, 2, 4; p = 24: 2, 4, 8; p = 48: 4, 9, 17; p = 96: 9, 17, 35). Both the confirm and the rule-out test are run
   at each spacing, and the true class is computed at each spacing. Question: at which spacing, N and p can the Chebyshev
   property be confirmed, for two and three components?
2. **Eigengap condition.** In v1 the two rule-out tests (sign-change and Chebyshev) over-rejected when lambda_1 and lambda_2 were
   nearly tied (AR(2) 0.3 at 24 points). Proposed rule: a rule-out rejection counts only if the smallest eigengap t-statistic of
   the first k + 1 eigenvalues exceeds 3. The threshold was chosen on v1; this run checks it on new designs.

## Arms
| Arm | Designs | p | N | Replicates | Scenarios |
|---|---|---|---|---|---|
| res | the 18 designs of v1 | 12, 24, 48, 96 | 300, 1000, 3000 | 1000 (500 at p = 96) | 216 |
| tie | designed Chebyshev eigenvectors (as `cheb_int`) with lambda_1 = (1 + d) lambda_2 (`tie12_d`) or lambda_2 = (1 + d) lambda_3 (`tie23_d`), d = 0.02, 0.05, 0.1, 0.2, 0.5 | 12, 24, 48 | 300, 1000, 3000 | 1000 | 90 |

306 scenarios, 279,000 replicates, one array task per scenario, about 190 core-hours on arseven.
The tie designs are Chebyshev with margin (true class 2 for k = 2 and k = 3), so every rule-out rejection there is an error.

## Reported per scenario (`merge_shards.py --all`)
Sign-change confirm; sign-change and Chebyshev rule-out, raw and with the eigengap condition; Chebyshev confirm at each spacing;
coverage and size of the 95% class set over {outside S_k, S_k minus C_k(h), C_k(h)} at each spacing, raw and with the condition.

## Checks before release
v2 reproduces every v1 eigenvector-test output on the same data and seeds (0 differences in 672 values). Local mini-run
(60 to 150 replicates): the tie designs reproduce the v1 failure (tie23_0.02, N = 3000: Chebyshev rule-out 0.20 raw, 0.00 with
the condition; AR(2) 0.3, p = 24: 0.17 raw, 0.007 with the condition), and coverage returns to 0.99 to 1.00.

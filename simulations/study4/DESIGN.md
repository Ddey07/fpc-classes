# Simulation v3: the nested class report at each resolution (15 Dec 2026)

Follows v1 (19 Nov, oscillation and eigenvector tests on the native grid) and v2 (23 Nov, Chebyshev at spacings in time, eigengap
condition, no oscillation tests). Background: `results/nested_check/nested_procedure_sim_check_2026-12-15.md` and project doc
`claude/nested_procedure_sim_check_2026-12-15.md`.

## Why a new run
The class report becomes an interval [l, u] on the ordinal scale 0 outside S, 1 S minus C, 2 C minus O, 3 O, from two fixed
sequences (confirm S, then C; rule out O, then C, then S). On the saved v2 replicates the interval loses half its exact reports
at coarse spacing, because C(h) at a coarse spacing does not imply S on the native grid (a fork). The fix is to state S at the
resolution of C(h). That needs (i) the sign-change class and its tests on subgrids, never run, and (ii) the oscillation test on
the same data sets as the spacing-based tests (v2 ran without it).

## Classes at resolution h (g = lag_for(p, h), rows c, c+g, c+2g, ... for every offset c)
- S(g): every v_j, j <= k, has at most j-1 sign changes on every offset subgrid and at least j-1 on the native grid.
  For g = 1 this is the native class (exactly j-1). S is contained in S(g).
- C(g): consecutive-row minors on the subgrids, as in v2. C(g) is contained in S(g) in every design and grid (check_scenarios.py:
  0 violations); for k = 2 it follows from orthogonality to v_1 > 0.
- O: the oscillation class; O is contained in C(g) for every g.
(A first definition, exactly j-1 sign changes on every subgrid, failed for k = 3 at h = 4, where subgrids have 3 points:
96 violations. It was replaced by the definition above.)

## Tests, all on the same data and bootstrap draws (B = 500)
| Test | Stored as |
|---|---|
| S confirm, native and at h = 1, 2, 4 | p-value (bisection over the band level), eigengap included |
| S rule out, native and at h = 1, 2, 4 | p-value; the eigengap condition (t > 3) is applied in the analysis |
| C confirm, lags 1, 2, 4 and h = 1, 2, 4 | min t (C_t, C_h) and t_gap, as v2 |
| C rule out, same lags and spacings | p-value (C_ro, Cro_h), as v2 |
| O rule out, orders 2 and 3, full and dyadic sets | rejections at 0.01, 0.0125, 0.025, 0.05, 0.10 (full order 3 for p <= 24) |

## Arms
| Arm | Designs | p | N | Replicates | Scenarios |
|---|---|---|---|---|---|
| res | the 18 designs of v1 and v2 | 12, 24, 48, 96 | 300, 1000, 3000 | 1000 (500 at p = 96) | 216 |
| tie | designed Chebyshev with nearly tied eigenvalues (as v2) | 12, 24, 48 | 300, 1000, 3000 | 1000 | 90 |
| obs | t6 curves, 10% and 30% missing, gaps (8 designs); unequal grid (8 kernel designs) | 24 | 300, 1000, 3000 | 1000 | 120 |

426 scenarios, 399,000 replicates, 544 array tasks, about 580 core-hours at development speed (about 1,300 on arseven).

## Reported (`analyze_v3.py`)
For each scenario, k = 2, 3 and resolution (native, h = 1, 2, 4): coverage, mean width, share with only the true class, mean
lower end and conflicts of the interval under P1 (fixed sequences with the alpha split), P1n (no split), P2 (borrowing: confirmed
C gives l = 2) and PCT (class percentages of the 15 Dec deck); size of every test against its own null; the joint exit from
S minus C with and without the split.

## Checks before release (`check_lib.py`)
1. Native sign-change p-values reproduce the v2 decisions at every level: 0 differences in 1,344 comparisons.
2. Subgrid sign-change tests: decision at a level against p-value <= level, 60 levels: 0 differences in 38,400.
3. Same data and seeds as saved replicates: v2 eigenvector tests 0 differences in 184 values; v1 oscillation tests 0 in 64.
4. Local mini-run (12 scenarios, 60 replicates): pipeline runs end to end; coverage of every procedure at least 0.95; with S at
   the resolution of C(h), P1 at h = 4 is close to the class percentages (k = 2, truth C, N = 3000: width 1.84 against 1.71).

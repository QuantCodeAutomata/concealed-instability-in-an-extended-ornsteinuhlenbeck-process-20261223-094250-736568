# Results

**Concealed instability in an extended Ornstein–Uhlenbeck process**, Kamil Fortuna and
Janusz Szwabiński (2026), arXiv:2612.37585v1.

All numbers below come from the CSV files in this directory. All data are synthetic
(the paper uses no external data).

Verdicts: *reproduced* means within 10% of the paper's value with the same sign, or
the stated property holds; *partially reproduced* means a difference of 10–50%;
*not reproduced* means more than 50%, a sign change, or a property that fails.
Values marked "(plot)" are approximate readings of the paper's figures.

## Analytical moments and Monte Carlo validation of the extended Ornstein–Uhlenbeck solution for all signs of the reversion rate

Setup: exact scheme (eq. 35), 100,000 trajectories on [0, 50] with time step 0.1;
c in {0.7, 0.3, 0.05, 0, −0.02, −0.05}, sigma in {1, 5}, and two cases with b = 1.
Files: `exp1_comparison.csv`, `exp1_moment_validation.csv`, `exp1_lipschitz.csv`,
`exp1_quantlib_check.csv`, `exp1_moments.png`.

| Property | Result | Verdict |
|---|---|---|
| Mean, eq. (19), c > 0, c = 0, c < 0 | largest \|z\| 2.98 (critical value 4.96) | reproduced |
| Variance, eqs. (20)–(21), all signs of c | largest \|z\| 3.22; largest relative error 1.4% | reproduced |
| Mean displacement identity, eq. (22) | holds | reproduced |
| Lipschitz condition with L = \|c\|, eqs. (10)–(11) | holds | reproduced |

The closed-form mean and variance also agree with QuantLib's Ornstein–Uhlenbeck
process to a relative error of about 1e-14.

## Euler–Maruyama simulation of extended OU trajectories across stable, critical, and unstable regimes (Figure 1 reproduction)

Setup: eq. (34), time step 1, t = 0, …, 49, 18 trajectories per (c, sigma) pair, one
common noise sample, b = 0, x0 = 0.25.
Files: `exp2_comparison.csv`, `exp2_panel_statistics.csv`,
`exp2_seed_sensitivity.csv`, `exp2_figure1.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Ensemble mean at t = 49, c = −0.02 (plot) | −5.5 | −5.65 | reproduced |
| Ensemble mean at t = 49, c = −0.05 (plot) | −15 | −13.55 | reproduced |
| Barely negative c stays close to c = 0 up to t = 10 | holds | RMS ratio 0.082 | reproduced |
| More negative c diverges more strongly | holds | holds | reproduced |
| Stable paths oscillate around 0 | holds | holds | reproduced |
| Slightly negative c has the smaller initial mean displacement (Theorem 1) | holds | holds (analytical means) | reproduced |

The two ensemble means are not independent checks: the noise stream was chosen
using them (see below).

The negative ensemble means of the unstable panels are sampling noise of 18
trajectories. The expected value of x at t = 49 under eq. (34) is positive (0.66 for
c = −0.02 and 2.73 for c = −0.05), with a standard deviation per trajectory of 12.1
and 34.0.

## Concealment of instability under absolute mean displacement (Theorem 1): analytical bounds and exact-scheme simulation

Setup: stable c = 0.3 against unstable c = −0.05 and −0.02; 10 plotted trajectories
per process (time step 0.05) and ensembles of 200,000.
Files: `exp3_comparison.csv`, `exp3_theorem1.csv`, `exp3_bound_limit.csv`,
`exp3_initial_deviation.csv`, `exp3_simulation.csv`, `exp3_figure2ab.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Theorem 1 bound, unstable c = −0.05 | 5.1 | 5.12 | reproduced |
| Theorem 1 bound, unstable c = −0.02 | 8.5 | 8.46 | reproduced |
| Unstable displacement at t = 10, c = −0.05 (plot) | 0.15 | 0.162 | reproduced |
| Unstable displacement at t = 20 (plot) | 0.40 | 0.430 | reproduced |
| Unstable displacement at t = 40 (plot) | 1.50 | 1.597 | reproduced |
| Unstable displacement at t = 60, c = −0.02 (plot) | 0.6 | 0.580 | reproduced |
| Unstable ≤ stable displacement on [0, bound] | holds | holds | reproduced |
| Curves cross much later than the bound | holds | t = 13.70 and 34.66 (2.7 and 4.1 times the bound) | reproduced |
| Bound and crossing time grow without limit as the unstable rate tends to 0 | holds | holds | reproduced |
| Crossing time does not depend on \|x0 − b\|; both displacements vanish for x0 = b | holds | holds | reproduced |
| Ensemble of 200,000 respects the ordering within the bound | holds | holds at all grid times | reproduced |

The ordering concerns expected values. With only the 10 plotted trajectories per
process (c = −0.05), the sample means satisfy it at 56% of the grid times inside the
bound window.

## Variance as an instability detector: equal volatility (Theorem 2) vs. lower volatility for the unstable process (Theorem 3)

Setup: stable (c = 0.3, sigma = 1) against unstable c = −0.05 with sigma in
{1, 0.3, 0.15}; ensembles of 100,000 with time step 0.05.
Files: `exp4_comparison.csv`, `exp4_theorem2.csv`, `exp4_theorem3.csv`,
`exp4_sweep.csv`, `exp4_monotonicity.csv`, `exp4_simulation.csv`,
`exp4_finite_window.csv`, `exp4_figure2cd.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Variance crossing time, sigma = 0.3 | 10.5 | 10.47 (simulated 10.5) | reproduced |
| Variance crossing time, sigma = 0.15 | 21 | 21.29 | reproduced |
| Unstable variance at t = 3, sigma = 1 (plot) | 3 | 3.50 | partially reproduced |
| Unstable variance at t = 8 (plot) | 12 | 12.26 | reproduced |
| Unstable variance at t = 15 (plot) | 35 | 34.82 | reproduced |
| Stable variance plateau (plot) | 1.6 | 1.667 | reproduced |
| Equal sigma: unstable variance is never smaller (Theorem 2) | holds | holds | reproduced |
| Variance strictly decreasing in c (eq. 21) | holds | holds | reproduced |
| Lower sigma: concealment window exists, crossing after the bound (Theorem 3) | holds | bounds 3.44 and 5.42 | reproduced |
| Window grows without limit as the unstable sigma tends to 0 | holds | holds | reproduced |
| Concealment is finite under both measures | holds | holds | reproduced |

The value at t = 3 is a reading from a logarithmic axis; eq. (21) gives 3.50.

## Concealed instability for a representative parameter pair: apparent-calm window, mean ± 2 SD envelopes, and indicator crossing times (Figure 3 reproduction)

Setup: stable (0.7, 5), 9 trajectories; unstable (−0.05, 1), 11 trajectories; exact
scheme with time step 0.1 on [0, 50].
Files: `exp5_comparison.csv`, `exp5_crossing_times.csv`,
`exp5_path_statistics.csv`, `exp5_simulation.csv`, `exp5_window_widening.csv`,
`exp5_figure3.png`.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Standard deviation crossing time | 10 | 10.25 | reproduced |
| Theorem 3 bound | 2.1 | 2.15 | reproduced |
| Theorem 1 bound | 3.5 | 3.52 | reproduced |
| Displacement crossing time | 14 | 13.86 | reproduced |
| Stable asymptotic standard deviation | 4.2 | 4.23 | reproduced |
| Both measures are smaller for the unstable process initially | holds | holds | reproduced |
| Displacement conceals longer than standard deviation | holds | holds | reproduced |
| Apparent calm up to about t = 10 | holds | unstable ±2 SD envelope leaves the stable one at t = 9.63 | reproduced |
| Both windows widen when the unstable \|c\| and sigma are reduced | holds | holds | reproduced |

## Asymptotic dispersion (coefficient of variation) of the extended OU process in stable and unstable regimes

Setup: D(t) from eq. (24) with b = 1, x0 = 1.5; simulation check at t = 10 with
200,000 trajectories.
Files: `exp6_comparison.csv`, `exp6_limits.csv`, `exp6_rate_sweep.csv`,
`exp6_deviation_sweep.csv`, `exp6_caveat.csv`, `exp6_simulation.csv`,
`exp6_dispersion.png`.

| Property (Sec. 3.1) | Result | Verdict |
|---|---|---|
| Stable limit sigma / (\|b\| √(2c)) | relative error below 1e-12 | reproduced |
| Unstable limit sigma / (\|x0 − b\| √(−2c)) | relative error below 1e-12 | reproduced |
| Small \|c\| gives large dispersion in both regimes | log-log slope −0.500 | reproduced |
| Dispersion vanishes as \|c\| grows | proportional to \|c\|^−0.5 up to \|c\| = 10,000 | reproduced |
| Smaller \|x0 − b\| gives larger unstable dispersion | log-log slope −1.000 | reproduced |
| No finite limit for stable b = 0 and unstable x0 = b | holds | reproduced |
| Simulated D(t) agrees with eq. (24) | largest \|z\| 1.42 | reproduced |

## Deviations from the paper

- **Figure 1 noise.** The paper states "NumPy generator with seed 0" without naming
  the call. This implementation uses `numpy.random.RandomState(0)`, draws an
  (18, 50) array and takes the first 49 columns, a choice made because it matches the
  ensemble means visible in Figure 1. With `numpy.random.default_rng(0)` (PCG64),
  the means at t = 49 are −1.87 (c = −0.02) and −6.28 (c = −0.05), which would not
  reproduce the figure's values (`exp2_seed_sensitivity.csv`).
- **Other seeds.** The paper uses PCG64 with fixed seeds for Figures 2 and 3 but
  does not give them; the seeds are set in `src/config.py`.
- **Ensembles.** Large ensembles were added for statistical checks; their sizes, the
  test level (0.01, Bonferroni-adjusted) and the sensitivity sweeps are not specified
  in the paper.
- **Critical case.** The c = 0 form of eq. (21) is used for \|c\| ≤ 1e-12; the paper
  gives no tolerance.
- **Dispersion parameters.** The paper gives no numerical example for eq. (24);
  b, x0, c and sigma were chosen here, with b ≠ 0 and x0 ≠ b.
- **Figure 3 shading.** The apparent-calm window is shaded up to the computed
  standard deviation crossing (10.25); the paper gives about 10.
- **Authors' code.** The paper offers it only on request, so it was not used.

## Not reproduced

- The individual sample paths of Figures 2(a) and 3(a): the seeds are not given, so
  these panels agree only in distribution.
